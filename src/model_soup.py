"""Model Soup (uniform weight averaging) for MathMind checkpoints of identical architecture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.model import MathTransformer, ModelConfig
from src.train_sft import save_checkpoint


def average_checkpoints(ckpts: list[Path], out_path: Path, weights: list[float] | None = None) -> None:
    if len(ckpts) < 2:
        raise ValueError("Provide at least 2 checkpoints to average.")
    if weights is None:
        weights = [1.0 / len(ckpts)] * len(ckpts)
    if len(weights) != len(ckpts):
        raise ValueError("weights length must match checkpoints length.")
    total_w = sum(weights)
    norm_w = [w / total_w for w in weights]

    loaded = [torch.load(p, map_location="cpu", weights_only=True) for p in ckpts]
    base_cfg = ModelConfig.from_dict(loaded[0]["model_config"])
    avg_state: dict[str, torch.Tensor] = {}

    keys = list(loaded[0]["model_state"].keys())
    for k in keys:
        t0 = loaded[0]["model_state"][k]
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for item, w in zip(loaded, norm_w):
                acc += w * item["model_state"][k].float()
            avg_state[k] = acc.to(t0.dtype)
        else:
            avg_state[k] = t0.clone()

    model = MathTransformer(base_cfg)
    model.load_state_dict(avg_state)

    base_meta = dict(loaded[0].get("meta", {}))
    soup_meta = {
        "stage": "soup",
        "sources": [str(p) for p in ckpts],
        "weights": norm_w,
        "reverse_cot_digits": bool(base_meta.get("reverse_cot_digits", False)),
        "scratchpad_mul": bool(base_meta.get("scratchpad_mul", False)),
        "scratchpad_div": bool(base_meta.get("scratchpad_div", False)),
        "scratchpad_addsub": bool(base_meta.get("scratchpad_addsub", False)),
        "use_nope": bool(base_cfg.use_nope),
        "yarn_scale": float(base_cfg.yarn_scale),
    }
    save_checkpoint(out_path, model, base_cfg, soup_meta)
    out_path.with_suffix(".json").write_text(json.dumps(soup_meta, indent=2), encoding="utf-8")
    print(f"Saved model soup ({len(ckpts)} ckpts) -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Average multiple MathMind checkpoints into a Model Soup")
    p.add_argument("--ckpts", nargs="+", required=True, help="List of checkpoint paths")
    p.add_argument("--weights", nargs="*", type=float, default=None, help="Optional relative weights")
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    average_checkpoints([Path(c) for c in args.ckpts], Path(args.out), args.weights or None)


if __name__ == "__main__":
    main()
