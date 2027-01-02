"""MathMind-8M-v1.5 Wave 3 Test-Time Compute (TTC): pureSC@K & Token-Level Entropy Spikes.

Zero-parameter runtime guards for MathMind-8M-v1.5:
1. `pure_sc_vote` / `generate_pure_sc`: greedy + temperature-sampled majority vote (`pureSC@K`).
2. `token_entropy`: exact Shannon entropy `H(p) = -sum(p * log(p))` per logit step.
3. `generate_with_entropy_guard`: monitors logit entropy on the first 1-2 digits after `=` in each
   SSA `<step>` node; on a spike (`H > entropy_threshold`), rolls back ONLY that `<step>` node
   and resamples locally instead of restarting the entire trace.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class EntropyGuardStats:
    n_steps_seen: int = 0
    n_spikes: int = 0
    n_rollbacks: int = 0
    max_digit_entropy: float = 0.0
    spike_positions: list[int] | None = None


def token_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Compute Shannon entropy in nats along the last dimension (`[..., V] -> [...]`)."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    p = log_p.exp()
    return -(p * log_p).sum(dim=-1)


def pure_sc_vote(answers: list[str | None]) -> tuple[str | None, dict[str, int]]:
    """Majority vote over canonical extracted answers, ignoring `None`."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None, {}
    counts = Counter(valid)
    # Deterministic tie-break: highest count, then earliest appearance
    best_ans = max(counts.keys(), key=lambda k: (counts[k], -valid.index(k)))
    return best_ans, dict(counts)


@torch.no_grad()
def generate_pure_sc(
    model: Any,
    tok: Any,
    prompt_ids: list[int],
    *,
    k: int = 8,
    temperature: float = 0.45,
    top_p: float = 0.92,
    max_new_tokens: int = 512,
    reverse_cot_digits: bool = True,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run `pureSC@K` (1 greedy + `K-1` nucleus-sampled rollouts) and majority-vote canonical answers."""
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    candidates: list[str | None] = []
    raw_texts: list[str] = []

    # 1. Greedy rollout
    gen_g, _, _ = model.generate(
        prompt_t,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
    )
    new_g = gen_g[0, len(prompt_ids) :].tolist()
    if tok.eos_id in new_g:
        new_g = new_g[: new_g.index(tok.eos_id)]
    dec_g = tok.decode(new_g, skip_special=False)
    raw_texts.append(dec_g)
    candidates.append(_extract_any_answer(tok, dec_g, reverse_cot_digits=reverse_cot_digits))

    # 2. K-1 stochastic rollouts in one batch
    if k > 1:
        batch_p = prompt_t.expand(k - 1, -1).contiguous()
        gen_s, _, _ = model.generate(
            batch_p,
            max_new_tokens=max_new_tokens,
            temperature=max(1e-3, temperature),
            eos_id=tok.eos_id,
            pad_id=tok.pad_id,
        )
        for i in range(k - 1):
            ids_i = gen_s[i, len(prompt_ids) :].tolist()
            if tok.eos_id in ids_i:
                ids_i = ids_i[: ids_i.index(tok.eos_id)]
            dec_i = tok.decode(ids_i, skip_special=False)
            raw_texts.append(dec_i)
            candidates.append(_extract_any_answer(tok, dec_i, reverse_cot_digits=reverse_cot_digits))

    if was_training:
        model.train()

    best, counts = pure_sc_vote(candidates)
    return {
        "answer": best,
        "greedy_answer": candidates[0],
        "counts": counts,
        "candidates": candidates,
        "raw_texts": raw_texts,
    }


def _extract_any_answer(tok: Any, decoded: str, *, reverse_cot_digits: bool = True) -> str | None:
    if hasattr(tok, "extract_w2_answer"):
        return tok.extract_w2_answer(decoded, reverse_cot_digits=reverse_cot_digits)
    q = tok.extract_rational_answer(decoded, reverse_cot_digits=reverse_cot_digits)
    if q is None:
        return None
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


@torch.no_grad()
def generate_with_entropy_guard(
    model: Any,
    tok: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 512,
    entropy_threshold: float = 1.35,
    max_rollbacks: int = 3,
    retry_temperature: float = 0.35,
    watch_digits_after_eq: int = 2,
    device: torch.device | None = None,
) -> tuple[list[int], EntropyGuardStats]:
    """Decode autoregressively with local `<step>` rollback on high-entropy digit spikes.

    Tracks the last `<step>` token boundary; whenever the model emits the first `1..watch_digits_after_eq`
    digit tokens immediately after `=` (or `=-`) with Shannon entropy `> entropy_threshold`,
    rolls back to that `<step>` boundary and resamples with `retry_temperature` (up to `max_rollbacks`).
    """
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    eq_id = tok.stoi["="]
    minus_id = tok.stoi["-"]
    step_id = tok.step_id
    eos_id = tok.eos_id
    digit_ids = tok.digit_ids

    seq: list[int] = list(prompt_ids)
    stats = EntropyGuardStats(spike_positions=[])
    last_step_pos: int | None = None
    digits_after_eq = 0
    watching_rhs_val = False
    in_retry_window = False
    retry_steps_remaining = 0

    max_total_iters = max_new_tokens + max_rollbacks * 32
    iters = 0
    while (len(seq) - len(prompt_ids)) < max_new_tokens and iters < max_total_iters:
        iters += 1
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        out = model(inp)
        logits = out[0] if isinstance(out, tuple) else out
        next_logits = logits[0, -1, :]
        ent = float(token_entropy(next_logits).item())

        if in_retry_window and retry_steps_remaining > 0:
            probs = F.softmax(next_logits.float() / max(1e-3, retry_temperature), dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
            retry_steps_remaining -= 1
            if retry_steps_remaining == 0:
                in_retry_window = False
        else:
            next_id = int(next_logits.argmax(dim=-1).item())

        # Check entropy spike on first 1..2 digits of an SSA node's RHS value
        if watching_rhs_val and next_id in digit_ids and digits_after_eq < watch_digits_after_eq:
            if ent > stats.max_digit_entropy:
                stats.max_digit_entropy = ent
            digits_after_eq += 1
            if ent > entropy_threshold:
                stats.n_spikes += 1
                assert stats.spike_positions is not None
                stats.spike_positions.append(len(seq) - len(prompt_ids))
                if last_step_pos is not None and stats.n_rollbacks < max_rollbacks and not in_retry_window:
                    # Roll back only the current <step> node
                    seq = seq[: last_step_pos + 1]
                    stats.n_rollbacks += 1
                    watching_rhs_val = False
                    digits_after_eq = 0
                    in_retry_window = True
                    retry_steps_remaining = 8
                    continue
        elif watching_rhs_val and next_id == minus_id and digits_after_eq == 0:
            # Allow unary minus immediately after `=` before watching digits
            pass
        elif watching_rhs_val and next_id not in digit_ids:
            watching_rhs_val = False
            digits_after_eq = 0

        seq.append(next_id)
        if next_id == step_id:
            last_step_pos = len(seq) - 1
            stats.n_steps_seen += 1
            watching_rhs_val = False
            digits_after_eq = 0
        elif next_id == eq_id:
            watching_rhs_val = True
            digits_after_eq = 0
        elif next_id == eos_id:
            break

    if was_training:
        model.train()

    return seq[len(prompt_ids) :], stats
