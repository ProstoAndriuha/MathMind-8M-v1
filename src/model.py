"""Modern tiny Decoder-only Transformer for algorithmic math reasoning.

Features:
  - RMSNorm (pre-norm)
  - QK-Norm (stabilizes RLVR and Muon)
  - RoPE (rotary position embeddings)
  - Abacus Embeddings with per-example random offset (arXiv:2405.17399)
  - SwiGLU MLP
  - PyTorch SDPA (FlashAttention path on RTX 4060 Ada)
  - Weight tying (tok_emb <-> lm_head)
  - Optional looped / recurrent depth (num_loops >= 1)
  - KV-cache fast batched generation with log-probs for RLVR
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 23
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 4
    ffn_dim: int | None = None
    max_seq_len: int = 384
    dropout: float = 0.0
    rope_theta: float = 10000.0
    rope_max_offset: int = 0
    use_nope: bool = False
    yarn_scale: float = 1.0
    use_abacus: bool = True
    abacus_max_pos: int = 64
    abacus_max_offset: int = 32
    num_loops: int = 1
    qk_norm: bool = True
    digit_token_ids: tuple[int, ...] = tuple(range(7, 17))
    pad_id: int = 0
    eos_id: int = 2
    # v1.5 architectural ablation flags (all False by default for full backward compatibility)
    use_paren_depth: bool = False
    lparen_id: int = 64
    rparen_id: int = 65
    use_pos_coupling: bool = False
    step_id: int = 5
    eq_id: int = 63
    use_deep_sup: bool = False
    use_diff_attn: bool = False
    use_resformer: bool = False
    use_mtp: bool = False

    def resolved_ffn_dim(self) -> int:
        if self.ffn_dim is not None:
            return self.ffn_dim
        raw = int(self.d_model * 8 / 3)
        return ((raw + 63) // 64) * 64

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["digit_token_ids"] = list(self.digit_token_ids)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ModelConfig":
        clean = dict(data)
        if "digit_token_ids" in clean:
            clean["digit_token_ids"] = tuple(int(x) for x in clean["digit_token_ids"])  # type: ignore[union-attr]
        return cls(**clean)  # type: ignore[arg-type]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    yarn_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # NTK-aware YaRN base frequency scaling for length extrapolation when yarn_scale > 1.0.
    eff_theta = theta
    if yarn_scale > 1.0 and head_dim > 2:
        eff_theta = theta * (yarn_scale ** (head_dim / (head_dim - 2)))
    freqs = 1.0 / (eff_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)  # [T, D/2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c = cos.unsqueeze(0).unsqueeze(0).type_as(x)
    s = sin.unsqueeze(0).unsqueeze(0).type_as(x)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def compute_abacus_positions(
    input_ids: torch.Tensor,
    digit_mask_lut: torch.Tensor,
    max_pos: int,
    max_offset: int,
    training: bool,
    prev_run_pos: torch.Tensor | None = None,
    fixed_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized run-length digit position counter with per-example random offset.

    All numbers inside the same example share the SAME offset k so units/tens/hundreds
    align across operands and intermediate steps (McLeish et al., arXiv:2405.17399).

    Returns:
        (abacus_pos [B, T], last_run_pos [B])
    """
    bsz, seq_len = input_ids.shape
    is_digit = digit_mask_lut[input_ids]  # [B, T] bool

    if prev_run_pos is not None and seq_len == 1:
        is_d = is_digit.squeeze(1)
        last_run = torch.where(is_d, prev_run_pos + 1, torch.zeros_like(prev_run_pos))
        run_pos = last_run.unsqueeze(1)
    else:
        d_long = is_digit.to(torch.long)
        cs = torch.cumsum(d_long, dim=1)
        reset_val = torch.where(is_digit, torch.zeros_like(cs), cs)
        last_reset = torch.cummax(reset_val, dim=1).values
        run_pos = cs - last_reset
        if prev_run_pos is not None:
            # Handle prefix continuation if ever called with seq_len > 1 and prev_run_pos.
            seen_non_digit = (~is_digit).cummax(dim=1).values
            leading_digits = (~seen_non_digit) & is_digit
            run_pos = torch.where(leading_digits, run_pos + prev_run_pos.unsqueeze(1), run_pos)
        last_run = run_pos[:, -1]

    if fixed_offsets is not None:
        offsets = fixed_offsets.view(bsz, 1)
    elif training and max_offset > 0:
        offsets = torch.randint(0, max_offset + 1, (bsz, 1), device=input_ids.device, dtype=torch.long)
    else:
        offsets = torch.zeros((bsz, 1), device=input_ids.device, dtype=torch.long)

    abacus_pos = torch.where(
        is_digit,
        (run_pos + offsets).clamp(min=1, max=max_pos - 1),
        torch.zeros_like(run_pos),
    )
    return abacus_pos, last_run


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.use_nope = cfg.use_nope
        self.use_diff_attn = cfg.use_diff_attn
        self.use_resformer = cfg.use_resformer
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        if self.use_diff_attn:
            assert self.n_heads % 2 == 0, "use_diff_attn requires even n_heads"
            self.diff_lambda_param = nn.Parameter(torch.full((self.n_heads // 2,), -0.5))
            self.diff_norm = RMSNorm(2 * self.head_dim)
        if self.use_resformer:
            self.v_res_alpha = nn.Parameter(torch.tensor(-2.2))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        v_first: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, T, D]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        v_raw = v

        if self.use_resformer and v_first is not None:
            alpha = torch.sigmoid(self.v_res_alpha).type_as(v)
            v = (1.0 - alpha) * v + alpha * v_first

        if not self.use_nope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        use_causal = kv_cache is None and attn_mask is None
        drop_p = self.dropout if self.training else 0.0
        if self.use_diff_attn:
            h2 = self.n_heads // 2
            q1, q2 = q[:, :h2], q[:, h2:]
            k1, k2 = k[:, :h2], k[:, h2:]
            v1, v2 = v[:, :h2], v[:, h2:]
            o1a = F.scaled_dot_product_attention(q1, k1, v1, attn_mask=attn_mask, dropout_p=drop_p, is_causal=use_causal)
            o1b = F.scaled_dot_product_attention(q1, k1, v2, attn_mask=attn_mask, dropout_p=drop_p, is_causal=use_causal)
            o2a = F.scaled_dot_product_attention(q2, k2, v1, attn_mask=attn_mask, dropout_p=drop_p, is_causal=use_causal)
            o2b = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=attn_mask, dropout_p=drop_p, is_causal=use_causal)
            o1 = torch.cat([o1a, o1b], dim=-1)  # [B, H/2, T, 2D]
            o2 = torch.cat([o2a, o2b], dim=-1)
            lam = torch.sigmoid(self.diff_lambda_param).view(1, h2, 1, 1).type_as(o1)
            diff_out = self.diff_norm(o1 - lam * o2)
            out = diff_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        else:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=drop_p,
                is_causal=use_causal,
            )
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.out_proj(out), new_cache, v_raw

    def forward_static(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        k_cache_layer: torch.Tensor,
        v_cache_layer: torch.Tensor,
        cache_pos: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, Q, D]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        if not self.use_nope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        dtype = k_cache_layer.dtype
        if q.dtype != dtype:
            q = q.to(dtype)
        if k.dtype != dtype:
            k = k.to(dtype)
        if v.dtype != dtype:
            v = v.to(dtype)

        k_cache_layer.index_copy_(2, cache_pos, k)
        v_cache_layer.index_copy_(2, cache_pos, v)

        out = F.scaled_dot_product_attention(
            q,
            k_cache_layer,
            v_cache_layer,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.out_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.resolved_ffn_dim(), cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        v_first: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        h, new_cache, v_raw = self.attn(
            self.attn_norm(x), cos, sin, attn_mask=attn_mask, kv_cache=kv_cache, v_first=v_first
        )
        x = x + self.drop(h)
        x = x + self.drop(self.mlp(self.mlp_norm(x)))
        return x, new_cache, v_raw

    def forward_static(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        k_cache_layer: torch.Tensor,
        v_cache_layer: torch.Tensor,
        cache_pos: torch.Tensor,
    ) -> torch.Tensor:
        h = self.attn.forward_static(
            self.attn_norm(x),
            cos,
            sin,
            attn_mask,
            k_cache_layer,
            v_cache_layer,
            cache_pos,
        )
        x = x + h
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MathTransformer(nn.Module):
    """Compact from-scratch math reasoning Transformer with Abacus + RoPE + optional looping."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        if cfg.use_abacus:
            self.abacus_emb = nn.Embedding(cfg.abacus_max_pos, cfg.d_model, padding_idx=0)
        else:
            self.abacus_emb = None

        self.paren_emb = nn.Embedding(17, cfg.d_model, padding_idx=0) if cfg.use_paren_depth else None
        self.role_emb = nn.Embedding(4, cfg.d_model, padding_idx=0) if cfg.use_pos_coupling else None
        if cfg.use_mtp:
            self.mtp_proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
            self.mtp_norm = RMSNorm(cfg.d_model)
        else:
            self.mtp_proj = None
            self.mtp_norm = None

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying saves params and sharpens tiny-vocab representations.
        self.lm_head.weight = self.tok_emb.weight

        # Register lookup table for fast vectorized digit detection.
        lut = torch.zeros(cfg.vocab_size, dtype=torch.bool)
        for tid in cfg.digit_token_ids:
            lut[tid] = True
        self.register_buffer("digit_mask_lut", lut, persistent=False)

        cos, sin = precompute_rope_cache(
            cfg.max_seq_len,
            cfg.d_model // cfg.n_heads,
            cfg.rope_theta,
            torch.device("cpu"),
            yarn_scale=cfg.yarn_scale,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Small residual init for output projections (prevents variance growth across layers/loops).
        scale = 0.02 / math.sqrt(2 * cfg.n_layers * max(1, cfg.num_loops))
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=scale)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=scale)
        if self.abacus_emb is not None:
            nn.init.normal_(self.abacus_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.abacus_emb.weight[0].zero_()
        if self.paren_emb is not None:
            nn.init.normal_(self.paren_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.paren_emb.weight[0].zero_()
        if self.role_emb is not None:
            nn.init.normal_(self.role_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.role_emb.weight[0].zero_()
        self._gen_paren_depth: torch.Tensor | None = None
        self._gen_role_state: torch.Tensor | None = None

        self._compile_decode_mode: str | None = None
        self._use_cuda_graph: bool = False
        self._compiled_decode_fns: dict[tuple[int, int, str], object] = {}
        self._cuda_graph_pool: dict[tuple[int, int, int, torch.dtype, str | None], dict[str, object]] = {}

    def compile_decode(self, mode: str | None = "default", *, use_cuda_graph: bool = True) -> None:
        """Enable or disable torch.compile and/or CUDA Graphs for static KV-cache decode steps."""
        if mode != self._compile_decode_mode or use_cuda_graph != self._use_cuda_graph:
            self._compiled_decode_fns.clear()
            self._cuda_graph_pool.clear()
            self._compile_decode_mode = mode
            self._use_cuda_graph = use_cuda_graph

    def clear_decode_cache(self) -> None:
        """Release cached CUDA Graphs and static decode buffers."""
        self._cuda_graph_pool.clear()

    def _get_decode_step_fn(self, loops: int, q_len: int, compile_mode: str | None):
        if compile_mode is None:
            return self._decode_step_static
        key = (loops, q_len, compile_mode)
        fn = self._compiled_decode_fns.get(key)
        if fn is None:
            fn = torch.compile(self._decode_step_static, mode=compile_mode, fullgraph=True)
            self._compiled_decode_fns[key] = fn
        return fn

    def _get_cuda_graph_entry(
        self,
        *,
        bsz: int,
        cache_cap: int,
        loops: int,
        dtype: torch.dtype,
        device: torch.device,
        compile_mode: str | None,
        q_lens: tuple[int, ...] = (1,),
    ) -> dict[str, object]:
        """Get or create shared static KV-cache buffers and captured CUDA Graphs for given q_lens."""
        pool_key = (bsz, cache_cap, loops, dtype, compile_mode)
        entry = self._cuda_graph_pool.get(pool_key)
        total_layers = self.cfg.n_layers * loops
        n_heads = self.cfg.n_heads
        head_dim = self.cfg.d_model // n_heads
        if entry is None:
            if not self.cfg.use_nope:
                self._ensure_rope(cache_cap, device)
            entry = {
                "k_cache": torch.zeros((total_layers, bsz, n_heads, cache_cap, head_dim), dtype=dtype, device=device),
                "v_cache": torch.zeros((total_layers, bsz, n_heads, cache_cap, head_dim), dtype=dtype, device=device),
                "valid_mask": torch.zeros((bsz, cache_cap), dtype=torch.bool, device=device),
                "ab_buf": torch.zeros((bsz,), dtype=torch.long, device=device) if self.abacus_emb is not None else None,
                "graphs": {},
            }
            self._cuda_graph_pool[pool_key] = entry

        graphs: dict[int, dict[str, object]] = entry["graphs"]  # type: ignore[assignment]
        k_cache: torch.Tensor = entry["k_cache"]  # type: ignore[assignment]
        v_cache: torch.Tensor = entry["v_cache"]  # type: ignore[assignment]
        ab_buf: torch.Tensor | None = entry["ab_buf"]  # type: ignore[assignment]

        for q_len in q_lens:
            if q_len in graphs:
                continue
            step_fn = self._get_decode_step_fn(loops, q_len, compile_mode)
            tok_buf = torch.zeros((bsz, q_len), dtype=torch.long, device=device)
            pos_buf = torch.arange(q_len, dtype=torch.long, device=device)
            mask_buf = torch.zeros((bsz, 1, q_len, cache_cap), dtype=torch.bool, device=device)
            mask_buf[:, :, :, :q_len] = True

            # Capture on a dedicated side stream after warmup (required by PyTorch CUDA Graph API).
            # cache_enabled=False prevents autocast from reusing external fp32->bf16 weight buffers
            # that would be freed upon exiting the autocast context.
            torch.cuda.synchronize(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            use_bf16 = dtype == torch.bfloat16
            with (
                torch.cuda.stream(stream),
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False),
            ):
                for _ in range(3):
                    _l, _r = step_fn(tok_buf, pos_buf, ab_buf, k_cache, v_cache, mask_buf, loops)
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)

            g = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(g),
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False),
            ):
                logits_out, run_out = step_fn(tok_buf, pos_buf, ab_buf, k_cache, v_cache, mask_buf, loops)

            graphs[q_len] = {
                "graph": g,
                "tok_buf": tok_buf,
                "pos_buf": pos_buf,
                "mask_buf": mask_buf,
                "logits_out": logits_out,
                "run_out": run_out,
            }

        return entry

    def _decode_step_static(
        self,
        input_ids: torch.Tensor,
        cache_pos: torch.Tensor,
        abacus_prev_run: torch.Tensor | None,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        attn_mask: torch.Tensor,
        loops: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Single static-shape decode or speculative-verify step (CUDA-graph / torch.compile safe)."""
        x = self.tok_emb(input_ids)

        run_pos_seq: torch.Tensor | None = None
        if self.abacus_emb is not None:
            is_digit = self.digit_mask_lut[input_ids]
            if abacus_prev_run is not None and input_ids.shape[1] == 1:
                is_d = is_digit.squeeze(1)
                last_run = torch.where(is_d, abacus_prev_run + 1, torch.zeros_like(abacus_prev_run))
                run_pos_seq = last_run.unsqueeze(1)
            else:
                d_long = is_digit.to(torch.long)
                cs = torch.cumsum(d_long, dim=1)
                reset_val = torch.where(is_digit, torch.zeros_like(cs), cs)
                last_reset = torch.cummax(reset_val, dim=1).values
                run_pos_seq = cs - last_reset
                if abacus_prev_run is not None:
                    seen_non_digit = (~is_digit).cummax(dim=1).values
                    leading_digits = (~seen_non_digit) & is_digit
                    run_pos_seq = torch.where(leading_digits, run_pos_seq + abacus_prev_run.unsqueeze(1), run_pos_seq)
            ab_pos = torch.where(
                is_digit,
                run_pos_seq.clamp(min=1, max=self.cfg.abacus_max_pos - 1),
                torch.zeros_like(run_pos_seq),
            )
            x = x + self.abacus_emb(ab_pos)

        if self.cfg.use_nope:
            cos = self.rope_cos[:1]
            sin = self.rope_sin[:1]
        else:
            cos = self.rope_cos.index_select(0, cache_pos)
            sin = self.rope_sin.index_select(0, cache_pos)

        cache_idx = 0
        for _ in range(loops):
            for block in self.blocks:
                x = block.forward_static(
                    x,
                    cos,
                    sin,
                    attn_mask,
                    k_cache[cache_idx],
                    v_cache[cache_idx],
                    cache_pos,
                )
                cache_idx += 1

        logits = self.lm_head(self.final_norm(x))
        return logits, run_pos_seq

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok_emb.weight.numel()
            if self.abacus_emb is not None:
                total -= self.abacus_emb.weight.numel()
        return total

    def _ensure_rope(self, end_pos: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if end_pos > self.rope_cos.shape[0] or self.rope_cos.device != device:
            new_len = max(end_pos, self.rope_cos.shape[0], self.cfg.max_seq_len)
            cos, sin = precompute_rope_cache(
                new_len,
                self.cfg.d_model // self.cfg.n_heads,
                self.cfg.rope_theta,
                device,
                yarn_scale=self.cfg.yarn_scale,
            )
            self.rope_cos = cos
            self.rope_sin = sin
        return self.rope_cos, self.rope_sin

    def _embed_inputs(
        self,
        input_ids: torch.Tensor,
        *,
        start_pos: int = 0,
        abacus_prev_run: torch.Tensor | None = None,
        abacus_offsets: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape
        x = self.tok_emb(input_ids)

        next_abacus_run: torch.Tensor | None = None
        if self.abacus_emb is not None:
            ab_pos, next_abacus_run = compute_abacus_positions(
                input_ids,
                self.digit_mask_lut,
                self.cfg.abacus_max_pos,
                self.cfg.abacus_max_offset,
                training=self.training,
                prev_run_pos=abacus_prev_run,
                fixed_offsets=abacus_offsets,
            )
            x = x + self.abacus_emb(ab_pos)

        if self.paren_emb is not None:
            delta = (input_ids == self.cfg.lparen_id).to(torch.long) - (input_ids == self.cfg.rparen_id).to(torch.long)
            if use_cache and start_pos > 0 and self._gen_paren_depth is not None:
                depth = (self._gen_paren_depth.unsqueeze(1) + torch.cumsum(delta, dim=1)).clamp(min=0, max=16)
            else:
                depth = torch.cumsum(delta, dim=1).clamp(min=0, max=16)
            if use_cache:
                self._gen_paren_depth = depth[:, -1]
            x = x + self.paren_emb(depth)

        if self.role_emb is not None:
            # Cross-Operand Position Coupling role within each <step>: 0=outside, 1=LHS/op1, 2=after 1st '=', 3=after 2nd '='
            is_step = input_ids == self.cfg.step_id
            is_eq = input_ids == self.cfg.eq_id
            if use_cache and start_pos > 0 and self._gen_role_state is not None and seq_len == 1:
                cur = self._gen_role_state
                cur = torch.where(is_step.squeeze(1), torch.ones_like(cur), cur)
                cur = torch.where(is_eq.squeeze(1), (cur + 1).clamp(max=3), cur)
                role = cur.unsqueeze(1)
            else:
                eq_cs = torch.cumsum(is_eq.to(torch.long), dim=1)
                step_eq_base = torch.where(is_step, eq_cs, torch.zeros_like(eq_cs)).cummax(dim=1).values
                seen_step = is_step.cummax(dim=1).values
                role = torch.where(seen_step, (1 + (eq_cs - step_eq_base)).clamp(min=1, max=3), torch.zeros_like(eq_cs))
            if use_cache:
                self._gen_role_state = role[:, -1]
            x = x + self.role_emb(role)

        return x, next_abacus_run

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        start_pos: int = 0,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        abacus_prev_run: torch.Tensor | None = None,
        abacus_offsets: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape
        x, next_abacus_run = self._embed_inputs(
            input_ids,
            start_pos=start_pos,
            abacus_prev_run=abacus_prev_run,
            abacus_offsets=abacus_offsets,
            use_cache=use_cache,
        )

        if self.training and self.cfg.rope_max_offset > 0 and start_pos == 0 and kv_caches is None:
            cos_all, sin_all = self._ensure_rope(self.cfg.rope_max_offset + seq_len, input_ids.device)
            off = torch.randint(0, self.cfg.rope_max_offset + 1, (), device=input_ids.device)
            pos_idx = off + torch.arange(seq_len, device=input_ids.device)
            cos = cos_all.index_select(0, pos_idx)
            sin = sin_all.index_select(0, pos_idx)
        else:
            cos_all, sin_all = self._ensure_rope(start_pos + seq_len, input_ids.device)
            cos = cos_all[start_pos : start_pos + seq_len]
            sin = sin_all[start_pos : start_pos + seq_len]

        loops = self.cfg.num_loops if num_loops is None else num_loops
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        cache_idx = 0
        v_first: torch.Tensor | None = None
        for _ in range(loops):
            for block in self.blocks:
                layer_cache = kv_caches[cache_idx] if kv_caches is not None else None
                x, nc, v_raw = block(x, cos, sin, attn_mask=attn_mask, kv_cache=layer_cache, v_first=v_first)
                if v_first is None and self.cfg.use_resformer:
                    v_first = v_raw
                if new_caches is not None:
                    new_caches.append(nc)
                cache_idx += 1

        logits = self.lm_head(self.final_norm(x))
        return logits, new_caches, next_abacus_run

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        num_loops: int | None = None,
        grad_checkpoint: bool = False,
        loss_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Training forward with optional Deep Supervision (all loops) and Multi-Token Prediction (t+2)."""
        bsz, seq_len = input_ids.shape
        x, _ = self._embed_inputs(input_ids, start_pos=0, use_cache=False)

        if self.training and self.cfg.rope_max_offset > 0:
            cos_all, sin_all = self._ensure_rope(self.cfg.rope_max_offset + seq_len, input_ids.device)
            off = torch.randint(0, self.cfg.rope_max_offset + 1, (), device=input_ids.device)
            pos_idx = off + torch.arange(seq_len, device=input_ids.device)
            cos = cos_all.index_select(0, pos_idx)
            sin = sin_all.index_select(0, pos_idx)
        else:
            cos_all, sin_all = self._ensure_rope(seq_len, input_ids.device)
            cos = cos_all[:seq_len]
            sin = sin_all[:seq_len]

        loops = self.cfg.num_loops if num_loops is None else num_loops
        v_first: torch.Tensor | None = None
        aux_losses: list[torch.Tensor] = []
        for lp_idx in range(loops):
            for block in self.blocks:
                if grad_checkpoint and self.training:
                    def _blk_fn(
                        h_in: torch.Tensor,
                        c_in: torch.Tensor,
                        s_in: torch.Tensor,
                        vf_in: torch.Tensor | None,
                        _b: TransformerBlock = block,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        out_h, _, out_v = _b(h_in, c_in, s_in, v_first=vf_in)
                        return out_h, out_v

                    x, v_raw = torch.utils.checkpoint.checkpoint(
                        _blk_fn, x, cos, sin, v_first, use_reentrant=False
                    )
                else:
                    x, _, v_raw = block(x, cos, sin, v_first=v_first)
                if v_first is None and self.cfg.use_resformer:
                    v_first = v_raw
            if self.cfg.use_deep_sup and lp_idx < loops - 1:
                lp_logits = self.lm_head(self.final_norm(x))
                aux_losses.append(
                    F.cross_entropy(lp_logits.view(-1, lp_logits.size(-1)), targets.view(-1), ignore_index=-100)
                )

        h_final = self.final_norm(x)
        logits = self.lm_head(h_final)
        logits_f = logits.float()
        if loss_weights is not None:
            per_tok = F.cross_entropy(
                logits_f.view(-1, logits_f.size(-1)),
                targets.view(-1),
                ignore_index=-100,
                reduction="none",
            )
            w_flat = loss_weights.view(-1).to(per_tok.dtype)
            valid = (targets.view(-1) != -100).to(per_tok.dtype)
            main_loss = (per_tok * w_flat * valid).sum() / (w_flat * valid).sum().clamp(min=1.0)
        else:
            main_loss = F.cross_entropy(logits_f.view(-1, logits_f.size(-1)), targets.view(-1), ignore_index=-100)
        if aux_losses:
            loss = 0.7 * main_loss + 0.3 * (sum(aux_losses) / len(aux_losses))
        else:
            loss = main_loss

        if self.cfg.use_mtp and self.mtp_proj is not None and self.mtp_norm is not None and seq_len > 1:
            next_tok_emb = self.tok_emb(input_ids[:, 1:])
            mtp_h = self.mtp_norm(self.mtp_proj(torch.cat([h_final[:, :-1], next_tok_emb], dim=-1)))
            mtp_logits = self.lm_head(mtp_h).float()
            mtp_loss = F.cross_entropy(
                mtp_logits.reshape(-1, mtp_logits.size(-1)),
                targets[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            loss = loss + 0.3 * mtp_loss
        return loss

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_id: int | None = None,
        pad_id: int | None = None,
        num_loops: int | None = None,
        return_logprobs: bool = False,
        use_static_cache: bool = True,
        compile_decode: bool | str | None = None,
        use_cuda_graph: bool | None = None,
        use_pld: bool = False,
        pld_ngram: int = 4,
        pld_draft_k: int = 6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Fast batched left-padded or unpadded KV-cached autoregressive generation.

        Uses preallocated static KV-cache by default (zero per-token torch.cat) and optional
        torch.compile CUDA-graph decode + Prompt Lookup / N-gram Speculative Decoding (PLD)
        for greedy batch=1 copying traces.

        Returns:
            (full_ids [B, T_prompt+T_gen], gen_mask [B, T_gen] bool, gen_logprobs [B, T_gen] or None)
        """
        was_training = self.training
        self.eval()
        eos = self.cfg.eos_id if eos_id is None else eos_id
        pad = self.cfg.pad_id if pad_id is None else pad_id
        bsz, prompt_len = prompt_ids.shape
        device = prompt_ids.device
        loops = self.cfg.num_loops if num_loops is None else num_loops

        if max_new_tokens <= 0:
            if was_training:
                self.train()
            empty_ids = torch.empty((bsz, 0), dtype=prompt_ids.dtype, device=device)
            empty_mask = torch.empty((bsz, 0), dtype=torch.bool, device=device)
            empty_lps = torch.empty((bsz, 0), dtype=torch.float32, device=device) if return_logprobs else None
            return prompt_ids.clone(), empty_mask, empty_lps

        # Build causal + left-pad attention mask if any padding exists in prompt.
        has_pad = bool((prompt_ids == pad).any().item())
        if has_pad:
            valid_prompt = prompt_ids != pad  # [B, P]
            causal = torch.tril(torch.ones((prompt_len, prompt_len), dtype=torch.bool, device=device))
            prompt_mask = causal.unsqueeze(0) & valid_prompt.unsqueeze(1)
            eye = torch.eye(prompt_len, dtype=torch.bool, device=device).unsqueeze(0)
            prompt_mask = (prompt_mask | eye).unsqueeze(1)  # [B, 1, P, P]
        else:
            valid_prompt = None
            prompt_mask = None

        logits, caches, ab_run = self.forward(
            prompt_ids,
            start_pos=0,
            attn_mask=prompt_mask,
            num_loops=loops,
            use_cache=True,
        )

        # Resolve compile mode and CUDA Graph flags for static decode steps.
        if compile_decode is True:
            compile_mode: str | None = "default"
        elif isinstance(compile_decode, str):
            compile_mode = compile_decode
        elif compile_decode is False:
            compile_mode = None
        else:
            compile_mode = self._compile_decode_mode

        cg_enabled = self._use_cuda_graph if use_cuda_graph is None else use_cuda_graph
        cg_enabled = bool(cg_enabled and device.type == "cuda")
        # Never mix inductor CUDAGraphTrees with manual CUDAGraph capture.
        if cg_enabled and compile_mode == "reduce-overhead":
            compile_mode = "default"

        if (
            self.cfg.use_paren_depth
            or self.cfg.use_pos_coupling
            or self.cfg.use_diff_attn
            or self.cfg.use_resformer
        ):
            use_static_cache = False

        if not use_static_cache:
            # Legacy dynamic-cat path kept for ablation / debugging.
            generated: list[torch.Tensor] = []
            gen_masks: list[torch.Tensor] = []
            gen_lps: list[torch.Tensor] = []
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)
            next_logits = logits[:, -1, :]
            key_valid = valid_prompt

            for step in range(max_new_tokens):
                masked_logits = next_logits.float().clone()
                if 0 <= pad < masked_logits.shape[-1]:
                    masked_logits[:, pad] = float("-inf")
                if return_logprobs:
                    raw_lp = F.log_softmax(masked_logits, dim=-1)
                if temperature <= 0.0:
                    next_tok = torch.argmax(masked_logits, dim=-1)
                else:
                    scaled = masked_logits / temperature
                    if top_k is not None and 0 < top_k < scaled.shape[-1]:
                        vals, _ = torch.topk(scaled, top_k, dim=-1)
                        scaled = scaled.masked_fill(scaled < vals[:, -1:], float("-inf"))
                    next_tok = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).squeeze(1)
                if return_logprobs:
                    lp = raw_lp.gather(1, next_tok.unsqueeze(1)).squeeze(1)

                active = ~finished
                tok_out = torch.where(active, next_tok, torch.full_like(next_tok, pad))
                generated.append(tok_out)
                gen_masks.append(active)
                if return_logprobs:
                    gen_lps.append(torch.where(active, lp, torch.zeros_like(lp)))

                finished = finished | (next_tok == eos)
                if bool(finished.all().item()):
                    break

                if step + 1 < max_new_tokens:
                    if key_valid is not None:
                        key_valid = torch.cat([key_valid, torch.ones((bsz, 1), dtype=torch.bool, device=device)], dim=1)
                        step_mask = key_valid.unsqueeze(1).unsqueeze(2)
                    else:
                        step_mask = None
                    step_logits, caches, ab_run = self.forward(
                        tok_out.unsqueeze(1),
                        start_pos=prompt_len + step,
                        kv_caches=caches,
                        abacus_prev_run=ab_run,
                        attn_mask=step_mask,
                        num_loops=loops,
                        use_cache=True,
                    )
                    next_logits = step_logits[:, -1, :]

            if was_training:
                self.train()
            gen_ids = torch.stack(generated, dim=1)
            gen_mask = torch.stack(gen_masks, dim=1)
            full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
            lps = torch.stack(gen_lps, dim=1) if return_logprobs else None
            return full_ids, gen_mask, lps

        # Preallocate static KV-cache once (bucketed capacity on CUDA to avoid compile/graph churn).
        assert caches is not None and len(caches) > 0
        total_layers = len(caches)
        k0, v0 = caches[0]
        n_heads, head_dim = k0.shape[1], k0.shape[3]
        # Prefer v0.dtype (bf16 under autocast) so both K and V stay in fast low-precision cache.
        cache_dtype = v0.dtype
        do_pld = bool(use_pld and bsz == 1 and temperature <= 0.0 and not return_logprobs)
        draft_k = max(2, int(pld_draft_k)) if do_pld else 0
        extra = draft_k + 1 if do_pld else 0
        needed = prompt_len + max_new_tokens + extra
        if device.type == "cuda":
            cache_cap = max(256, ((needed + 255) // 256) * 256)
        else:
            cache_cap = needed

        if not self.cfg.use_nope:
            self._ensure_rope(cache_cap, device)

        pos_arange = torch.arange(cache_cap, device=device, dtype=torch.long)

        if cg_enabled:
            q_lens = (1, draft_k + 1) if do_pld else (1,)
            cg_entry = self._get_cuda_graph_entry(
                bsz=bsz,
                cache_cap=cache_cap,
                loops=loops,
                dtype=cache_dtype,
                device=device,
                compile_mode=compile_mode,
                q_lens=q_lens,
            )
            k_cache: torch.Tensor = cg_entry["k_cache"]  # type: ignore[assignment]
            v_cache: torch.Tensor = cg_entry["v_cache"]  # type: ignore[assignment]
            valid_mask: torch.Tensor = cg_entry["valid_mask"]  # type: ignore[assignment]
            ab_buf: torch.Tensor | None = cg_entry["ab_buf"]  # type: ignore[assignment]
            cg_graphs: dict[int, dict[str, object]] = cg_entry["graphs"]  # type: ignore[assignment]
            if ab_buf is not None and ab_run is not None:
                ab_buf.copy_(ab_run)
        else:
            k_cache = torch.zeros((total_layers, bsz, n_heads, cache_cap, head_dim), dtype=cache_dtype, device=device)
            v_cache = torch.zeros((total_layers, bsz, n_heads, cache_cap, head_dim), dtype=cache_dtype, device=device)
            valid_mask = torch.zeros((bsz, cache_cap), dtype=torch.bool, device=device)
            ab_buf = None
            cg_graphs = {}

        for i, (kp, vp) in enumerate(caches):
            k_cache[i, :, :, :prompt_len, :] = kp.to(cache_dtype)
            v_cache[i, :, :, :prompt_len, :] = vp.to(cache_dtype)
        del caches

        valid_mask.zero_()
        if valid_prompt is not None:
            valid_mask[:, :prompt_len] = valid_prompt
        else:
            valid_mask[:, :prompt_len] = True

        # Prompt Lookup / N-gram Speculative Decoding (greedy, batch=1, zero-retrain, mathematically lossless).
        if do_pld:
            causal_k = torch.tril(torch.ones((draft_k + 1, draft_k + 1), dtype=torch.bool, device=device))
            if cg_enabled:
                g1 = cg_graphs[1]
                gk = cg_graphs[draft_k + 1]
                graph_1: torch.cuda.CUDAGraph = g1["graph"]  # type: ignore[assignment]
                tok_buf_1: torch.Tensor = g1["tok_buf"]  # type: ignore[assignment]
                pos_buf_1: torch.Tensor = g1["pos_buf"]  # type: ignore[assignment]
                mask_buf_1: torch.Tensor = g1["mask_buf"]  # type: ignore[assignment]
                logits_out_1: torch.Tensor = g1["logits_out"]  # type: ignore[assignment]
                run_out_1: torch.Tensor | None = g1["run_out"]  # type: ignore[assignment]

                graph_k: torch.cuda.CUDAGraph = gk["graph"]  # type: ignore[assignment]
                tok_buf_k: torch.Tensor = gk["tok_buf"]  # type: ignore[assignment]
                pos_buf_k: torch.Tensor = gk["pos_buf"]  # type: ignore[assignment]
                mask_buf_k: torch.Tensor = gk["mask_buf"]  # type: ignore[assignment]
                logits_out_k: torch.Tensor = gk["logits_out"]  # type: ignore[assignment]
                run_out_k: torch.Tensor | None = gk["run_out"]  # type: ignore[assignment]
                step_fn_1 = None
                step_fn_k = None
            else:
                step_fn_1 = self._get_decode_step_fn(loops, 1, compile_mode)
                step_fn_k = self._get_decode_step_fn(loops, draft_k + 1, compile_mode)
                pos_buf_1 = torch.zeros((1,), dtype=torch.long, device=device)
                pos_buf_k = torch.zeros((draft_k + 1,), dtype=torch.long, device=device)
                tok_buf_1 = torch.zeros((1, 1), dtype=prompt_ids.dtype, device=device)
                tok_buf_k = torch.zeros((1, draft_k + 1), dtype=prompt_ids.dtype, device=device)
                mask_buf_1 = torch.zeros((1, 1, 1, cache_cap), dtype=torch.bool, device=device)
                mask_buf_k = torch.zeros((1, 1, draft_k + 1, cache_cap), dtype=torch.bool, device=device)

            seq_tokens: list[int] = prompt_ids[0].tolist()
            if has_pad:
                seq_tokens = [t for t in seq_tokens if t != pad]
            ngram = max(2, int(pld_ngram))
            ngram_pos: dict[tuple[int, ...], int] = {}
            for idx in range(len(seq_tokens) - ngram):
                ngram_pos[tuple(seq_tokens[idx : idx + ngram])] = idx + ngram

            out_tokens: list[int] = []
            masked0 = logits[0, -1, :].float()
            if 0 <= pad < masked0.shape[-1]:
                masked0[pad] = float("-inf")
            next_tid = int(torch.argmax(masked0).item())
            out_tokens.append(next_tid)
            seq_tokens.append(next_tid)
            if len(seq_tokens) > ngram:
                ngram_pos[tuple(seq_tokens[-ngram - 1 : -1])] = len(seq_tokens) - 1

            cur_pos = prompt_len
            while next_tid != eos and len(out_tokens) < max_new_tokens:
                rem = max_new_tokens - len(out_tokens)
                draft: list[int] | None = None
                if rem >= draft_k and len(seq_tokens) >= ngram:
                    m = ngram_pos.get(tuple(seq_tokens[-ngram:]))
                    if m is not None and m + draft_k <= len(seq_tokens) - 1:
                        cand = seq_tokens[m : m + draft_k]
                        if pad not in cand:
                            draft = cand

                if draft is not None:
                    tok_buf_k[0, 0] = next_tid
                    for di, dt in enumerate(draft):
                        tok_buf_k[0, di + 1] = dt
                    pos_buf_k.copy_(pos_arange[cur_pos : cur_pos + draft_k + 1])
                    mask_buf_k.copy_(valid_mask.unsqueeze(1).unsqueeze(2).expand(1, 1, draft_k + 1, cache_cap))
                    mask_buf_k[0, 0, :, cur_pos : cur_pos + draft_k + 1] = causal_k
                    if cg_enabled:
                        graph_k.replay()
                        v_logits = logits_out_k
                        run_seq = run_out_k
                    else:
                        assert step_fn_k is not None
                        v_logits, run_seq = step_fn_k(
                            tok_buf_k,
                            pos_buf_k,
                            ab_run,
                            k_cache,
                            v_cache,
                            mask_buf_k,
                            loops,
                        )
                    v_f = v_logits[0].float()
                    if 0 <= pad < v_f.shape[-1]:
                        v_f[:, pad] = float("-inf")
                    pred_ids = torch.argmax(v_f, dim=-1).tolist()

                    acc = 0
                    while acc < draft_k and pred_ids[acc] == draft[acc]:
                        acc += 1
                    accepted = draft[:acc] + [pred_ids[acc]]

                    valid_mask[0, cur_pos : cur_pos + acc + 1] = True
                    if run_seq is not None:
                        if cg_enabled and ab_buf is not None:
                            ab_buf.copy_(run_seq[:, acc])
                        else:
                            ab_run = run_seq[:, acc].clone()
                    cur_pos += acc + 1

                    for t in accepted:
                        out_tokens.append(t)
                        seq_tokens.append(t)
                        if len(seq_tokens) > ngram:
                            ngram_pos[tuple(seq_tokens[-ngram - 1 : -1])] = len(seq_tokens) - 1
                        next_tid = t
                        if t == eos or len(out_tokens) >= max_new_tokens:
                            break
                else:
                    tok_buf_1[0, 0] = next_tid
                    pos_buf_1.copy_(pos_arange[cur_pos : cur_pos + 1])
                    valid_mask[0, cur_pos] = True
                    mask_buf_1[:, 0, 0, :].copy_(valid_mask)
                    if cg_enabled:
                        graph_1.replay()
                        s_logits = logits_out_1
                        run_seq = run_out_1
                    else:
                        assert step_fn_1 is not None
                        s_logits, run_seq = step_fn_1(
                            tok_buf_1,
                            pos_buf_1,
                            ab_run,
                            k_cache,
                            v_cache,
                            mask_buf_1,
                            loops,
                        )
                    if run_seq is not None:
                        if cg_enabled and ab_buf is not None:
                            ab_buf.copy_(run_seq[:, -1])
                        else:
                            ab_run = run_seq[:, -1].clone()
                    cur_pos += 1
                    s_f = s_logits[0, -1, :].float()
                    if 0 <= pad < s_f.shape[-1]:
                        s_f[pad] = float("-inf")
                    next_tid = int(torch.argmax(s_f).item())
                    out_tokens.append(next_tid)
                    seq_tokens.append(next_tid)
                    if len(seq_tokens) > ngram:
                        ngram_pos[tuple(seq_tokens[-ngram - 1 : -1])] = len(seq_tokens) - 1

            if was_training:
                self.train()
            gen_ids = torch.tensor([out_tokens], dtype=prompt_ids.dtype, device=device)
            gen_mask = torch.ones_like(gen_ids, dtype=torch.bool)
            full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
            return full_ids, gen_mask, None

        # Standard batched static KV-cache decode (with optional CUDA Graph + torch.compile).
        if cg_enabled:
            g1 = cg_graphs[1]
            graph_1 = g1["graph"]  # type: ignore[assignment]
            tok_buf = g1["tok_buf"]  # type: ignore[assignment]
            pos_buf = g1["pos_buf"]  # type: ignore[assignment]
            mask_buf = g1["mask_buf"]  # type: ignore[assignment]
            logits_out = g1["logits_out"]  # type: ignore[assignment]
            run_out = g1["run_out"]  # type: ignore[assignment]
            mask_buf[:, 0, 0, :].copy_(valid_mask)
            step_fn = None
        else:
            step_fn = self._get_decode_step_fn(loops, 1, compile_mode)
            pos_buf = torch.zeros((1,), dtype=torch.long, device=device)
            tok_buf = torch.zeros((bsz, 1), dtype=prompt_ids.dtype, device=device)
            mask_buf = valid_mask.unsqueeze(1).unsqueeze(2)
        ones_b1 = torch.ones((bsz, 1), dtype=torch.bool, device=device)

        generated_buf = torch.full((bsz, max_new_tokens), pad, dtype=prompt_ids.dtype, device=device)
        gen_mask_buf = torch.zeros((bsz, max_new_tokens), dtype=torch.bool, device=device)
        gen_lp_buf = (
            torch.zeros((bsz, max_new_tokens), dtype=torch.float32, device=device) if return_logprobs else None
        )
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        next_logits = logits[:, -1, :]

        # Reduce GPU->CPU sync overhead by polling finished.all() every 8 steps on CUDA.
        check_every = 8 if (device.type == "cuda" and max_new_tokens >= 16) else 1
        steps_run = 0

        for step in range(max_new_tokens):
            masked_logits = next_logits.float()
            if 0 <= pad < masked_logits.shape[-1]:
                masked_logits = masked_logits.clone()
                masked_logits[:, pad] = float("-inf")
            if return_logprobs:
                raw_lp = F.log_softmax(masked_logits, dim=-1)
            if temperature <= 0.0:
                next_tok = torch.argmax(masked_logits, dim=-1)
            else:
                scaled = masked_logits / temperature
                if top_k is not None and 0 < top_k < scaled.shape[-1]:
                    vals, _ = torch.topk(scaled, top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < vals[:, -1:], float("-inf"))
                next_tok = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).squeeze(1)
            if return_logprobs:
                lp = raw_lp.gather(1, next_tok.unsqueeze(1)).squeeze(1)

            active = ~finished
            tok_out = torch.where(active, next_tok, torch.full_like(next_tok, pad))
            generated_buf[:, step] = tok_out
            gen_mask_buf[:, step] = active
            if gen_lp_buf is not None:
                gen_lp_buf[:, step] = torch.where(active, lp, torch.zeros_like(lp))

            finished = finished | (next_tok == eos)
            steps_run = step + 1
            if (steps_run % check_every == 0 or steps_run == max_new_tokens) and bool(finished.all().item()):
                break

            if step + 1 < max_new_tokens:
                cur_pos = prompt_len + step
                pos_buf.copy_(pos_arange[cur_pos : cur_pos + 1])
                tok_buf[:, 0] = tok_out
                if cg_enabled:
                    mask_buf[:, 0, 0, :].index_copy_(1, pos_buf, ones_b1)
                    graph_1.replay()
                    if run_out is not None and ab_buf is not None:
                        ab_buf.copy_(run_out[:, -1])
                    next_logits = logits_out[:, -1, :]
                else:
                    assert step_fn is not None
                    valid_mask.index_copy_(1, pos_buf, ones_b1)
                    step_logits, run_seq = step_fn(
                        tok_buf,
                        pos_buf,
                        ab_run,
                        k_cache,
                        v_cache,
                        mask_buf,
                        loops,
                    )
                    if run_seq is not None:
                        ab_run = run_seq[:, -1].clone()
                    next_logits = step_logits[:, -1, :]

        if was_training:
            self.train()

        # Trim trailing all-finished padding steps caused by batched EOS polling.
        any_active = gen_mask_buf[:, :steps_run].any(dim=0)
        nz = torch.nonzero(any_active, as_tuple=False)
        actual_len = int(nz[-1].item()) + 1 if nz.numel() > 0 else 0

        gen_ids = generated_buf[:, :actual_len]
        gen_mask = gen_mask_buf[:, :actual_len]
        full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
        lps = gen_lp_buf[:, :actual_len] if gen_lp_buf is not None else None
        return full_ids, gen_mask, lps
