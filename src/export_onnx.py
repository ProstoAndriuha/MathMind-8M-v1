"""Export MathMind checkpoints to standalone KV-cached ONNX (FP32 + INT8) and benchmark CPU parity."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.ast_math import evaluate_trace
from src.model import MathTransformer
from src.tokenizer import MathTokenizer
from src.train_sft import load_checkpoint


class OnnxMathTransformer(nn.Module):
    """ONNX-friendly KV-cached wrapper (supports v1 and v1.5 Super-Combo: paren_depth, pos_coupling, resformer)."""

    def __init__(self, model: MathTransformer) -> None:
        super().__init__()
        self.cfg = model.cfg
        self.tok_emb = model.tok_emb
        self.abacus_emb = model.abacus_emb
        self.paren_emb = model.paren_emb
        self.role_emb = model.role_emb
        self.blocks = model.blocks
        self.final_norm = model.final_norm
        self.lm_head = model.lm_head
        self.loops = self.cfg.num_loops
        self.n_heads = self.cfg.n_heads
        self.head_dim = self.cfg.d_model // self.cfg.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.register_buffer("rope_cos", model.rope_cos.float(), persistent=False)
        self.register_buffer("rope_sin", model.rope_sin.float(), persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        abacus_pos: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        paren_depth: torch.Tensor | None = None,
        role_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        past_len = past_k.shape[3]
        total_len = past_len + seq_len

        x = self.tok_emb(input_ids)
        if self.abacus_emb is not None:
            x = x + self.abacus_emb(abacus_pos)
        if self.paren_emb is not None and paren_depth is not None:
            x = x + self.paren_emb(paren_depth)
        if self.role_emb is not None and role_pos is not None:
            x = x + self.role_emb(role_pos)

        q_pos = past_len + torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
        k_pos = torch.arange(total_len, device=input_ids.device, dtype=torch.long)
        causal_ok = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [T, P+T]
        attn_bias = torch.where(
            causal_ok,
            torch.zeros((seq_len, total_len), dtype=x.dtype, device=input_ids.device),
            torch.full((seq_len, total_len), -1e9, dtype=x.dtype, device=input_ids.device),
        ).view(1, 1, seq_len, total_len)

        cos = self.rope_cos.index_select(0, q_pos) if not self.cfg.use_nope else None
        sin = self.rope_sin.index_select(0, q_pos) if not self.cfg.use_nope else None

        present_k_list: list[torch.Tensor] = []
        present_v_list: list[torch.Tensor] = []
        cache_idx = 0
        v_first: torch.Tensor | None = None

        for _ in range(self.loops):
            for block in self.blocks:
                h_in = block.attn_norm(x)
                qkv = block.attn.qkv(h_in).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
                q = qkv[:, :, 0, :, :]
                k = qkv[:, :, 1, :, :]
                v = qkv[:, :, 2, :, :]
                q = block.attn.q_norm(q).transpose(1, 2)
                k = block.attn.k_norm(k).transpose(1, 2)
                v = v.transpose(1, 2)
                v_raw = v

                if self.cfg.use_resformer and v_first is not None:
                    alpha = torch.sigmoid(block.attn.v_res_alpha).type_as(v)
                    v = (1.0 - alpha) * v + alpha * v_first
                if v_first is None and self.cfg.use_resformer:
                    v_first = v_raw

                if cos is not None and sin is not None:
                    d2 = self.head_dim // 2
                    c = cos.view(1, 1, seq_len, d2)
                    s = sin.view(1, 1, seq_len, d2)
                    q = torch.cat([q[..., :d2] * c - q[..., d2:] * s, q[..., :d2] * s + q[..., d2:] * c], dim=-1)
                    k = torch.cat([k[..., :d2] * c - k[..., d2:] * s, k[..., :d2] * s + k[..., d2:] * c], dim=-1)

                k_all = torch.cat([past_k[cache_idx], k], dim=2)
                v_all = torch.cat([past_v[cache_idx], v], dim=2)
                present_k_list.append(k_all)
                present_v_list.append(v_all)
                cache_idx += 1

                scores = torch.matmul(q, k_all.transpose(-2, -1)) * self.scale + attn_bias
                probs = torch.softmax(scores, dim=-1)
                attn_out = torch.matmul(probs, v_all)
                attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, self.cfg.d_model)
                x = x + block.attn.out_proj(attn_out)

                mlp_in = block.mlp_norm(x)
                gate, up = block.mlp.w_gate_up(mlp_in).chunk(2, dim=-1)
                x = x + block.mlp.w_down(torch.nn.functional.silu(gate) * up)

        logits = self.lm_head(self.final_norm(x))
        present_k = torch.stack(present_k_list, dim=0)
        present_v = torch.stack(present_v_list, dim=0)
        return logits, present_k, present_v


def compute_paren_depth_np(
    token_ids: list[int],
    lparen_id: int,
    rparen_id: int,
    prev_depth: int = 0,
) -> tuple[np.ndarray, int]:
    """Compute parenthesis nesting depth [0..16] for a sequence chunk."""
    out = np.zeros((1, len(token_ids)), dtype=np.int64)
    d = prev_depth
    for i, tid in enumerate(token_ids):
        if tid == lparen_id:
            d += 1
        elif tid == rparen_id:
            d -= 1
        d_clamped = max(0, min(16, d))
        out[0, i] = d_clamped
        d = d_clamped
    return out, d


def compute_role_pos_np(
    token_ids: list[int],
    step_id: int,
    eq_id: int,
    prev_role: int = 0,
) -> tuple[np.ndarray, int]:
    """Compute Cross-Operand Position Coupling role [0..3] for a sequence chunk."""
    out = np.zeros((1, len(token_ids)), dtype=np.int64)
    role = prev_role
    for i, tid in enumerate(token_ids):
        if tid == step_id:
            role = 1
        elif tid == eq_id and role > 0:
            role = min(3, role + 1)
        out[0, i] = role
    return out, role


def compute_abacus_np(
    token_ids: list[int],
    digit_ids: set[int],
    max_pos: int,
    prev_run: int = 0,
) -> tuple[np.ndarray, int]:
    """Compute Abacus digit run positions for a single sequence chunk."""
    out = np.zeros((1, len(token_ids)), dtype=np.int64)
    run = prev_run
    for i, tid in enumerate(token_ids):
        if tid in digit_ids:
            run += 1
            out[0, i] = min(run, max_pos - 1)
        else:
            run = 0
            out[0, i] = 0
    return out, run


def generate_onnx(
    session: ort.InferenceSession,
    tok: MathTokenizer,
    expr: str,
    *,
    n_eff_layers: int,
    n_heads: int,
    head_dim: int,
    digit_token_ids: tuple[int, ...] = tuple(range(7, 17)),
    abacus_max_pos: int = 64,
    lparen_id: int = 64,
    rparen_id: int = 65,
    step_id: int = 5,
    eq_id: int = 63,
    max_new_tokens: int = 1024,
) -> tuple[list[int], float]:
    """Greedy KV-cached generation via ONNX Runtime (CPU/edge)."""
    digit_ids = set(digit_token_ids)
    input_names = {inp.name for inp in session.get_inputs()}
    need_pd = "paren_depth" in input_names
    need_rp = "role_pos" in input_names
    prompt_ids = tok.encode(tok.format_prompt(expr))
    t0 = time.perf_counter()

    ids_arr = np.array([prompt_ids], dtype=np.int64)
    ab_arr, run = compute_abacus_np(prompt_ids, digit_ids, abacus_max_pos, prev_run=0)
    pk = np.zeros((n_eff_layers, 1, n_heads, 0, head_dim), dtype=np.float32)
    pv = np.zeros((n_eff_layers, 1, n_heads, 0, head_dim), dtype=np.float32)

    feeds: dict[str, np.ndarray] = {"input_ids": ids_arr, "abacus_pos": ab_arr, "past_k": pk, "past_v": pv}
    prev_depth = 0
    prev_role = 0
    if need_pd:
        pd_arr, prev_depth = compute_paren_depth_np(prompt_ids, lparen_id, rparen_id, prev_depth=0)
        feeds["paren_depth"] = pd_arr
    if need_rp:
        rp_arr, prev_role = compute_role_pos_np(prompt_ids, step_id, eq_id, prev_role=0)
        feeds["role_pos"] = rp_arr

    logits, pk, pv = session.run(None, feeds)
    next_logits = logits[0, -1].copy()
    next_logits[tok.pad_id] = -1e9
    next_tid = int(np.argmax(next_logits))

    out_ids = [next_tid]
    while next_tid != tok.eos_id and len(out_ids) < max_new_tokens:
        ids_arr = np.array([[next_tid]], dtype=np.int64)
        ab_arr, run = compute_abacus_np([next_tid], digit_ids, abacus_max_pos, prev_run=run)
        feeds = {"input_ids": ids_arr, "abacus_pos": ab_arr, "past_k": pk, "past_v": pv}
        if need_pd:
            pd_arr, prev_depth = compute_paren_depth_np([next_tid], lparen_id, rparen_id, prev_depth=prev_depth)
            feeds["paren_depth"] = pd_arr
        if need_rp:
            rp_arr, prev_role = compute_role_pos_np([next_tid], step_id, eq_id, prev_role=prev_role)
            feeds["role_pos"] = rp_arr
        logits, pk, pv = session.run(None, feeds)
        next_logits = logits[0, -1].copy()
        next_logits[tok.pad_id] = -1e9
        next_tid = int(np.argmax(next_logits))
        out_ids.append(next_tid)

    dt = time.perf_counter() - t0
    return out_ids, dt


def export_checkpoint(
    ckpt_path: Path,
    out_dir: Path,
    *,
    quantize_int8: bool = True,
    opset: int = 18,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    model, cfg, meta = load_checkpoint(ckpt_path, cpu)
    model.eval().float()
    if not cfg.use_nope:
        model._ensure_rope(max(cfg.max_seq_len, 2048), cpu)

    wrapper = OnnxMathTransformer(model).eval()
    n_eff = cfg.n_layers * cfg.num_loops
    n_heads = cfg.n_heads
    head_dim = cfg.d_model // cfg.n_heads

    dummy_ids = torch.tensor([[1, 7, 8, 17, 9, 3]], dtype=torch.long)
    dummy_ab = torch.tensor([[0, 1, 2, 0, 1, 0]], dtype=torch.long)
    dummy_pk = torch.zeros((n_eff, 1, n_heads, 4, head_dim), dtype=torch.float32)
    dummy_pv = torch.zeros((n_eff, 1, n_heads, 4, head_dim), dtype=torch.float32)

    export_inputs: list[torch.Tensor] = [dummy_ids, dummy_ab, dummy_pk, dummy_pv]
    input_names = ["input_ids", "abacus_pos", "past_k", "past_v"]
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch", 1: "seq_len"},
        "abacus_pos": {0: "batch", 1: "seq_len"},
        "past_k": {1: "batch", 3: "past_len"},
        "past_v": {1: "batch", 3: "past_len"},
        "logits": {0: "batch", 1: "seq_len"},
        "present_k": {1: "batch", 3: "total_len"},
        "present_v": {1: "batch", 3: "total_len"},
    }
    if cfg.use_paren_depth or cfg.use_pos_coupling:
        dummy_pd = torch.zeros_like(dummy_ids)
        dummy_rp = torch.zeros_like(dummy_ids)
        export_inputs.extend([dummy_pd, dummy_rp])
        input_names.extend(["paren_depth", "role_pos"])
        dynamic_axes["paren_depth"] = {0: "batch", 1: "seq_len"}
        dynamic_axes["role_pos"] = {0: "batch", 1: "seq_len"}

    stem = ckpt_path.stem
    fp32_path = out_dir / f"{stem}_fp32.onnx"
    int8_path = out_dir / f"{stem}_int8.onnx"

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            tuple(export_inputs),
            str(fp32_path),
            input_names=input_names,
            output_names=["logits", "present_k", "present_v"],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    info: dict[str, object] = {
        "ckpt": str(ckpt_path),
        "params": model.num_parameters(),
        "fp32_onnx": str(fp32_path),
        "fp32_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "config": cfg.to_dict(),
        "meta": {k: v for k, v in meta.items() if isinstance(v, (bool, int, float, str))},
    }

    if quantize_int8:
        prep_path = out_dir / f"{stem}_prep.onnx"
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
        )
        prep_path.unlink(missing_ok=True)
        _dedup_onnx_initializers(int8_path)
        onnx.checker.check_model(str(int8_path))
        info["int8_onnx"] = str(int8_path)
        info["int8_mb"] = round(int8_path.stat().st_size / (1024 * 1024), 2)

    meta_path = out_dir / f"{stem}_onnx_meta.json"
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def _dedup_onnx_initializers(model_path: Path) -> None:
    """Merge byte-identical initializers duplicated across shared looped layers."""
    m = onnx.load(str(model_path))
    seen: dict[tuple[int, tuple[int, ...], bytes], str] = {}
    remap: dict[str, str] = {}
    kept = []
    for init in m.graph.initializer:
        raw = init.raw_data if init.raw_data else init.SerializeToString()
        key = (int(init.data_type), tuple(int(d) for d in init.dims), raw)
        if key in seen:
            remap[init.name] = seen[key]
        else:
            seen[key] = init.name
            kept.append(init)
    if remap:
        for node in m.graph.node:
            for i, inp in enumerate(node.input):
                if inp in remap:
                    node.input[i] = remap[inp]
        del m.graph.initializer[:]
        m.graph.initializer.extend(kept)
        onnx.save(m, str(model_path))


def main() -> None:
    p = argparse.ArgumentParser(description="Export MathMind to ONNX (FP32 + INT8) and verify CPU parity")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="runs/onnx")
    p.add_argument("--no-int8", action="store_true")
    p.add_argument("--verify", action="store_true", help="Run logit parity + CPU speed benchmark")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    info = export_checkpoint(ckpt_path, out_dir, quantize_int8=not args.no_int8)
    print(f"Exported FP32 ONNX: {info['fp32_onnx']} ({info['fp32_mb']} MB)")
    if "int8_onnx" in info:
        print(f"Exported INT8 ONNX: {info['int8_onnx']} ({info['int8_mb']} MB)")

    if not args.verify:
        return

    tok = MathTokenizer()
    cpu = torch.device("cpu")
    model, cfg, meta = load_checkpoint(ckpt_path, cpu)
    model.eval().float()
    rev = bool(meta.get("reverse_cot_digits", False))
    mul_sp = bool(meta.get("scratchpad_mul", False))
    div_sp = bool(meta.get("scratchpad_div", False))
    addsub_sp = bool(meta.get("scratchpad_addsub", False))
    n_eff = cfg.n_layers * cfg.num_loops
    head_dim = cfg.d_model // cfg.n_heads

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(str(info["fp32_onnx"]), sess_options=so, providers=["CPUExecutionProvider"])
    sess_int8 = (
        ort.InferenceSession(str(info["int8_onnx"]), sess_options=so, providers=["CPUExecutionProvider"])
        if "int8_onnx" in info
        else None
    )

    test_exprs = [
        "123 + 456 * 7 - 89",
        "(-45 + 987) * (-23) - 1024 / 16",
        "482917 * 6384",
        "987641 / 37",
        "123456 + 789012 - 345678",
        "12*(34-56)+78*(-9+10)-11*12+13",
    ]

    # 1. Exact prefill logit parity check (PyTorch FP32 vs ONNX FP32)
    p0 = tok.encode(tok.format_prompt(test_exprs[2]))
    with torch.no_grad():
        pt_logits, _, _ = model(torch.tensor([p0], dtype=torch.long), use_cache=False)
    ab0, _ = compute_abacus_np(p0, set(cfg.digit_token_ids), cfg.abacus_max_pos)
    pk0 = np.zeros((n_eff, 1, cfg.n_heads, 0, head_dim), dtype=np.float32)
    pv0 = np.zeros((n_eff, 1, cfg.n_heads, 0, head_dim), dtype=np.float32)
    ort_logits, _, _ = sess_fp32.run(
        None, {"input_ids": np.array([p0], dtype=np.int64), "abacus_pos": ab0, "past_k": pk0, "past_v": pv0}
    )
    max_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
    print(f"\nPrefill max |PT - ONNX_FP32| logit diff: {max_diff:.2e}")

    # 2. End-to-end greedy parity & CPU tok/s
    torch.set_num_threads(args.threads)
    totals = {
        "pt_cpu": {"tok": 0, "sec": 0.0, "ok": 0},
        "onnx_fp32": {"tok": 0, "sec": 0.0, "ok": 0, "exact": 0},
        "onnx_int8": {"tok": 0, "sec": 0.0, "ok": 0, "exact": 0},
    }
    print(f"\n{'expr':<34} {'tok':>5} {'PT_CPU':>9} {'FP32':>9} {'INT8':>9} {'ans_ok(PT/32/8)':>16} {'ex32/8':>8}")
    print("-" * 96)
    for expr in test_exprs:
        p_t = torch.tensor([tok.encode(tok.format_prompt(expr))], dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad():
            full_ids, gen_mask, _ = model.generate(p_t, max_new_tokens=1024, temperature=0.0, use_static_cache=True)
        dt_pt = time.perf_counter() - t0
        pt_ids = full_ids[0, p_t.shape[1] :].tolist()
        pt_v = evaluate_trace(
            expr,
            *tok.parse_completion(tok.decode(pt_ids), reverse_cot_digits=rev),
            scratchpad_mul=mul_sp,
            scratchpad_div=div_sp,
            scratchpad_addsub=addsub_sp,
        )
        totals["pt_cpu"]["tok"] += len(pt_ids)
        totals["pt_cpu"]["sec"] += dt_pt
        totals["pt_cpu"]["ok"] += int(pt_v.answer_correct)

        f32_ids, dt_32 = generate_onnx(
            sess_fp32,
            tok,
            expr,
            n_eff_layers=n_eff,
            n_heads=cfg.n_heads,
            head_dim=head_dim,
            digit_token_ids=cfg.digit_token_ids,
            abacus_max_pos=cfg.abacus_max_pos,
        )
        f32_v = evaluate_trace(
            expr,
            *tok.parse_completion(tok.decode(f32_ids), reverse_cot_digits=rev),
            scratchpad_mul=mul_sp,
            scratchpad_div=div_sp,
            scratchpad_addsub=addsub_sp,
        )
        totals["onnx_fp32"]["tok"] += len(f32_ids)
        totals["onnx_fp32"]["sec"] += dt_32
        totals["onnx_fp32"]["ok"] += int(f32_v.answer_correct)
        totals["onnx_fp32"]["exact"] += int(f32_ids == pt_ids)

        if sess_int8 is not None:
            i8_ids, dt_8 = generate_onnx(
                sess_int8,
                tok,
                expr,
                n_eff_layers=n_eff,
                n_heads=cfg.n_heads,
                head_dim=head_dim,
                digit_token_ids=cfg.digit_token_ids,
                abacus_max_pos=cfg.abacus_max_pos,
            )
            i8_v = evaluate_trace(
                expr,
                *tok.parse_completion(tok.decode(i8_ids), reverse_cot_digits=rev),
                scratchpad_mul=mul_sp,
                scratchpad_div=div_sp,
                scratchpad_addsub=addsub_sp,
            )
            totals["onnx_int8"]["tok"] += len(i8_ids)
            totals["onnx_int8"]["sec"] += dt_8
            totals["onnx_int8"]["ok"] += int(i8_v.answer_correct)
            totals["onnx_int8"]["exact"] += int(i8_ids == pt_ids)
            tps_8 = f"{len(i8_ids)/dt_8:6.1f}/s"
            ok_str = f"{int(pt_v.answer_correct)}/{int(f32_v.answer_correct)}/{int(i8_v.answer_correct)}"
            ex_str = f"{int(f32_ids==pt_ids)}/{int(i8_ids==pt_ids)}"
        else:
            tps_8 = "n/a"
            ok_str = f"{int(pt_v.answer_correct)}/{int(f32_v.answer_correct)}/-"
            ex_str = f"{int(f32_ids==pt_ids)}/-"

        print(
            f"{expr[:34]:<34} {len(pt_ids):5d} {len(pt_ids)/dt_pt:6.1f}/s "
            f"{len(f32_ids)/dt_32:6.1f}/s {tps_8:>9} {ok_str:>16} {ex_str:>8}"
        )

    print("-" * 96)
    pt_tps = totals["pt_cpu"]["tok"] / max(1e-9, totals["pt_cpu"]["sec"])
    f32_tps = totals["onnx_fp32"]["tok"] / max(1e-9, totals["onnx_fp32"]["sec"])
    i8_tps = totals["onnx_int8"]["tok"] / max(1e-9, totals["onnx_int8"]["sec"]) if sess_int8 else 0.0
    print(
        f"CPU summary ({args.threads}T): PT_CPU={pt_tps:.1f} tok/s ({totals['pt_cpu']['ok']}/{len(test_exprs)} ok) | "
        f"ONNX_FP32={f32_tps:.1f} tok/s ({totals['onnx_fp32']['ok']}/{len(test_exprs)} ok, exact={totals['onnx_fp32']['exact']}/{len(test_exprs)}) | "
        f"ONNX_INT8={i8_tps:.1f} tok/s ({totals['onnx_int8']['ok']}/{len(test_exprs)} ok, exact={totals['onnx_int8']['exact']}/{len(test_exprs)})"
    )


if __name__ == "__main__":
    main()
