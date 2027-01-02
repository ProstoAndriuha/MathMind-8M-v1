"""Muon (Newton-Schulz orthogonalized momentum) + AdamW hybrid optimizer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonal factor of 2D matrix G using quintic Newton-Schulz."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = g.is_cuda and torch.cuda.get_device_capability(g.device)[0] >= 8
    x = g.bfloat16() if use_bf16 else g.float()
    transposed = g.shape[0] > g.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D hidden Transformer weight matrices.

    Applies Nesterov momentum followed by Newton-Schulz orthogonalization and
    RMS-matched step scaling (Moonlight convention: 0.2 * sqrt(max(m, n))).
    """

    def __init__(
        self,
        params: list[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.ndim != 2:
                    raise ValueError(f"Muon only accepts 2D params, got shape {tuple(g.shape)}")
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - beta)
                update = g.lerp(buf, beta) if nesterov else buf
                ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                # RMS-aligned scaling keeps Muon lr comparable across layer widths.
                scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * scale)

        return loss


class HybridOptimizer:
    """Wraps Muon (2D hidden matrices) + AdamW (embeddings, norms, heads, 1D params)."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]) -> None:
        self.optimizers = optimizers

    @property
    def param_groups(self) -> list[dict[str, object]]:
        groups: list[dict[str, object]] = []
        for opt in self.optimizers:
            groups.extend(opt.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def scaler_unscale(self, scaler: torch.amp.GradScaler) -> None:
        for opt in self.optimizers:
            scaler.unscale_(opt)

    def scaler_step(self, scaler: torch.amp.GradScaler) -> None:
        for opt in self.optimizers:
            scaler.step(opt)

    def set_lr_scale(self, scale: float, base_lrs: list[float]) -> None:
        idx = 0
        for opt in self.optimizers:
            for g in opt.param_groups:
                g["lr"] = base_lrs[idx] * scale
                idx += 1

    def get_base_lrs(self) -> list[float]:
        return [float(g["lr"]) for opt in self.optimizers for g in opt.param_groups]

    def state_dict(self) -> list[dict[str, object]]:
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states: list[dict[str, object]]) -> None:
        for opt, st in zip(self.optimizers, states):
            opt.load_state_dict(st)


def build_optimizer(
    model: nn.Module,
    kind: str = "muon",
    *,
    lr: float = 1e-3,
    muon_lr: float = 0.02,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
) -> HybridOptimizer:
    """Build either Muon+AdamW hybrid or pure AdamW wrapped in HybridOptimizer."""
    kind = kind.lower()
    if kind == "adamw":
        decay, no_decay = [], []
        for _, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            fused=torch.cuda.is_available(),
        )
        return HybridOptimizer([opt])

    if kind == "muon":
        muon_params: list[torch.nn.Parameter] = []
        adam_decay: list[torch.nn.Parameter] = []
        adam_no_decay: list[torch.nn.Parameter] = []
        seen_ids: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            is_emb_or_head = ("_emb" in name) or ("lm_head" in name)
            if p.ndim == 2 and not is_emb_or_head:
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_no_decay.append(p)

        opts: list[torch.optim.Optimizer] = []
        if muon_params:
            opts.append(Muon(muon_params, lr=muon_lr, weight_decay=weight_decay))
        opts.append(
            torch.optim.AdamW(
                [
                    {"params": adam_decay, "weight_decay": 0.0},
                    {"params": adam_no_decay, "weight_decay": 0.0},
                ],
                lr=lr,
                betas=betas,
                fused=torch.cuda.is_available(),
            )
        )
        return HybridOptimizer(opts)

    raise ValueError(f"Unknown optimizer kind: {kind!r}")
