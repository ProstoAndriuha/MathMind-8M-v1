"""Export MathMind-8M-v1.5 Stage A to INT8 ONNX and verify on all 350 held-out problems."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import onnxruntime as ort

from src.export_onnx import export_checkpoint, generate_onnx
from src.v15_ssa import MathTokenizerV15, build_v15_edge_suite, build_v15_standard_suite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="runs/mathmind_8m_v15_stage_a.pt")
    ap.add_argument("--out-dir", type=str, default="runs/onnx")
    ap.add_argument("--out-json", type=str, default="runs/v15_stage_a_onnx_eval.json")
    ap.add_argument("--n-per-bucket", type=int, default=50)
    ap.add_argument("--n-standard", type=int, default=100)
    ap.add_argument("--seed", type=int, default=9999)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    if args.skip_export:
        meta_path = out_dir / f"{ckpt_path.stem}_onnx_meta.json"
        info = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        print(f"Exporting {ckpt_path} -> {out_dir} ...")
        info = export_checkpoint(ckpt_path, out_dir, quantize_int8=True)
        print(f"Exported FP32 ({info['fp32_mb']} MB) & INT8 ({info.get('int8_mb')} MB)")

    cfg = info["config"]
    int8_path = info["int8_onnx"]
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(int8_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

    tok = MathTokenizerV15()
    suite = build_v15_edge_suite(n_per_bucket=args.n_per_bucket, seed=args.seed)
    suite["standard"] = build_v15_standard_suite(n=args.n_standard, seed=args.seed)

    n_eff_layers = int(cfg["n_layers"]) * int(cfg["num_loops"])
    n_heads = int(cfg["n_heads"])
    head_dim = int(cfg["d_model"]) // n_heads
    digit_token_ids = tuple(int(x) for x in cfg["digit_token_ids"])
    abacus_max_pos = int(cfg["abacus_max_pos"])

    results: dict[str, object] = {}
    total_ok = 0
    total_n = 0
    total_dt = 0.0
    t_all = time.perf_counter()

    for bucket, traces in suite.items():
        ok = 0
        b_dt = 0.0
        for t in traces:
            out_ids, dt = generate_onnx(
                session,
                tok,  # type: ignore[arg-type]
                t.expr,
                n_eff_layers=n_eff_layers,
                n_heads=n_heads,
                head_dim=head_dim,
                digit_token_ids=digit_token_ids,
                abacus_max_pos=abacus_max_pos,
                max_new_tokens=args.max_new_tokens,
            )
            b_dt += dt
            if tok.eos_id in out_ids:
                out_ids = out_ids[: out_ids.index(tok.eos_id)]
            decoded = tok.decode(out_ids, skip_special=False)
            pred = tok.extract_answer(decoded, reverse_cot_digits=True)
            if pred == t.answer:
                ok += 1
        n = len(traces)
        total_ok += ok
        total_n += n
        total_dt += b_dt
        results[bucket] = {
            "ok": ok,
            "n": n,
            "acc": round(ok / max(1, n), 4),
            "avg_ms": round((b_dt / max(1, n)) * 1000.0, 1),
        }
        print(f"  {bucket:24s}: {ok:3d}/{n:3d} ({ok/max(1,n)*100:5.1f}%) avg={b_dt/max(1,n)*1000:6.1f} ms")

    overall = {
        "ok": total_ok,
        "n": total_n,
        "acc": round(total_ok / max(1, total_n), 4),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    payload = {
        "onnx_info": info,
        "overall": overall,
        "buckets": results,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nINT8 ONNX overall: {total_ok}/{total_n} ({overall['acc']*100:.1f}%) in {overall['elapsed_s']}s")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
