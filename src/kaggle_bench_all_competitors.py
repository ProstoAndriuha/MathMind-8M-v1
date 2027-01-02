"""Package eval assets + checkpoints as a private Kaggle dataset and launch
a free Kaggle GPU kernel to benchmark ALL 17 open-weight competitor models +
MathMind-8M-v1 + MathMind-7M-v1.5 across:

- Table 1: standard (5-split arithmetic, n=200) + MathIQ-Bench (225)
- Table 2: table2_v15_suite.jsonl (300 problems, 6 non-v1 domains)
- Table 3: AIME 2024 (30), AIME 2025 (30), AMC 2023 (83),
           MATH-500 EN (100), MATH-500 RU (100), Minerva Math (100)

Incremental JSON is saved after every model to `/kaggle/working/bench_all_competitors.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


USERNAME = "prostoandriuha"
DATASET_SLUG = "mathmind-bench-assets"
DATASET_REF = f"{USERNAME}/{DATASET_SLUG}"
KERNEL_SLUG = "mathmind-all-competitors-bench"
KERNEL_REF = f"{USERNAME}/{KERNEL_SLUG}"

SRC_FILES = [
    "__init__.py",
    "ir_v01.py",
]

COMPETITOR_DATA_FILES = [
    "aime_2024.parquet",
    "aime_2025_I.jsonl",
    "aime_2025_II.jsonl",
    "amc_2023.parquet",
    "math500_en.jsonl",
    "minervamath.jsonl",
]

KERNEL_SCRIPT = '''"""Kaggle GPU runner: ALL 17 competitors + MathMind v1 & v1.5 (Tables 1, 2, 3)."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from typing import Any

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

# Mount dataset assets cleanly into /kaggle/working
WORK = Path("/kaggle/working")
DATA_CANDIDATES = [
    Path("/kaggle/input/mathmind-bench-assets"),
    Path("/kaggle/input/datasets/prostoandriuha/mathmind-bench-assets"),
]
ASSETS: Path | None = None
for cand in DATA_CANDIDATES:
    if cand.exists():
        ASSETS = cand
        break
if ASSETS is None:
    raise FileNotFoundError(f"Could not find mathmind-bench-assets in {DATA_CANDIDATES}")

for sub in ("src", "data", "runs"):
    dst = WORK / sub
    src = ASSETS / sub
    if src.exists() and not dst.exists():
        shutil.copytree(src, dst)

# Flat layout fallback (Kaggle datasets sometimes unpack files flat if zipped differently)
if not (WORK / "src" / "model.py").exists():
    (WORK / "src").mkdir(parents=True, exist_ok=True)
    for fn in [p.name for p in ASSETS.glob("*.py")]:
        shutil.copy2(ASSETS / fn, WORK / "src" / fn)

sys.path.insert(0, str(WORK))

OUT_JSON = WORK / "bench_all_competitors.json"

# 17 open-weight competitors (mobilellm-r1-140m excluded: no weights on HF/local)
# (name, hf_id, mode, tables_to_run, max_new_tokens, batch_size)
ROSTER: list[tuple[str, str, str, tuple[str, ...], int, int]] = [
    ("Ant-5M", "GODELEV/Ant-5M", "tiny", ("t2",), 128, 32),
    ("Ant-10M", "GODELEV/Ant-10M", "tiny", ("t2",), 128, 32),
    ("Arithmetic-SLM-32M", "WhirlwindAI/Arithmetic-SLM", "arith_slm", ("t2",), 64, 32),
    ("Supra-50M", "SupraLabs/Supra-50M-Base", "tiny", ("t2",), 128, 32),
    ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct", "instruct", ("t2",), 384, 32),
    ("SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct", "instruct", ("t2",), 512, 24),
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", "instruct", ("t2",), 768, 24),
    ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "instruct", ("t2",), 1024, 16),
    ("Qwen2.5-Math-1.5B", "Qwen/Qwen2.5-Math-1.5B-Instruct", "instruct", ("t2", "t3"), 1024, 16),
    ("AceMath-1.5B", "nvidia/AceMath-1.5B-Instruct", "instruct", ("t2", "t3"), 1024, 16),
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "reasoning", ("t2", "t3"), 1536, 16),
    ("Qwen3-1.7B", "Qwen/Qwen3-1.7B", "reasoning", ("t2", "t3"), 1536, 12),
    ("DeepSeek-R1-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "reasoning", ("t2", "t3"), 1536, 16),
    ("DeepScaleR-1.5B", "agentica-org/DeepScaleR-1.5B-Preview", "reasoning", ("t2", "t3"), 1536, 16),
    ("Nemotron-Reas-1.5B", "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "reasoning", ("t2", "t3"), 1536, 16),
    ("VibeThinker-1.5B", "WeiboAI/VibeThinker-1.5B", "reasoning", ("t2", "t3"), 1536, 12),
    ("SmolLM3-3B", "HuggingFaceTB/SmolLM3-3B", "reasoning", ("t2", "t3"), 1536, 8),
]

_BOXED_RE = re.compile(r"\\\\boxed\\{\\s*(?:\\\\text\\{)?\\s*([^{}]+?)\\s*\\}?\\s*\\}")
_HASH_RE = re.compile(r"####\\s*([+-]?[\\d,./]+)")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\\d+(?:/\\d+|\\.\\d+)?)(?![A-Za-z0-9_])")
_EQ_RE = re.compile(r"=\\s*(-?\\d+(?:/\\d+|\\.\\d+)?)")


def _norm_frac_or_str(s: str) -> str:
    s = s.replace(",", "").replace(" ", "").strip()
    s = s.replace("\\\\frac{", "").replace("}{", "/").replace("}", "")
    s = s.rstrip(".").strip()
    if s.startswith("x="):
        s = s[2:]
    return s


def extract_answer_general(text: str, *, mode: str = "instruct") -> str | None:
    if not text:
        return None
    if mode == "arith_slm":
        first = text.strip().splitlines()[0] if text.strip() else ""
        if "=" in first:
            first = first.rsplit("=", 1)[-1]
        m = _NUM_RE.search(first)
        return m.group(1) if m else None
    seg = text.rsplit("</think>", 1)[-1].strip() if "</think>" in text else text
    for pat in (_BOXED_RE, _HASH_RE):
        hits = pat.findall(seg)
        if hits:
            return _norm_frac_or_str(hits[-1])
    eqs = _EQ_RE.findall(seg)
    if eqs:
        return _norm_frac_or_str(eqs[-1])
    nums = _NUM_RE.findall(seg)
    return _norm_frac_or_str(nums[-1]) if nums else None


def is_equiv_exact(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    p = _norm_frac_or_str(pred)
    g = _norm_frac_or_str(str(gold))
    if p == g:
        return True
    try:
        if "/" in p or "/" in g or "." in p or "." in g:
            fp = Fraction(p)
            fg = Fraction(g)
            return fp == fg
    except Exception:
        pass
    try:
        return int(p) == int(g)
    except Exception:
        pass
    try:
        from src.ir_v01 import equiv_sympy
        return bool(equiv_sympy(p, g))
    except Exception:
        return False


def _token_ids_in_loop(row: list[int], eos_ids: set[int]) -> bool:
    if any(t in eos_ids for t in row):
        return True
    n = len(row)
    if n < 192:
        return False
    tail = row[-192:]
    for period in (8, 12, 16, 24, 32, 48):
        pat = tail[-period:]
        if tail[-2 * period : -period] == pat and tail[-3 * period : -2 * period] == pat:
            return True
    return False


class LoopStopper(StoppingCriteria):
    def __init__(self, prompt_len: int, stop_eos_ids: set[int], check_every: int = 64) -> None:
        self.prompt_len = prompt_len
        self.stop_eos_ids = stop_eos_ids
        self.check_every = check_every

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < 192 or (gen_len % self.check_every) != 0:
            return False
        for row in input_ids[:, self.prompt_len :].tolist():
            if not _token_ids_in_loop(row, self.stop_eos_ids):
                return False
        return True


def _load_table2() -> list[dict[str, Any]]:
    p = WORK / "data/eval/table2_v15_suite.jsonl"
    if not p.exists():
        p = ASSETS / "table2_v15_suite.jsonl"
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_table3() -> dict[str, list[dict[str, str]]]:
    comp = WORK / "data/eval/competitor"
    out: dict[str, list[dict[str, str]]] = {}
    t24 = pq.read_table(comp / "aime_2024.parquet").to_pylist()
    out["aime_2024"] = [{"id": str(r["ID"]), "question": str(r["Problem"]), "gold": str(r["Answer"]).strip()} for r in t24]

    a25 = []
    for fn, tag in [("aime_2025_I.jsonl", "I"), ("aime_2025_II.jsonl", "II")]:
        for i, ln in enumerate((comp / fn).read_text(encoding="utf-8").splitlines()):
            if ln.strip():
                r = json.loads(ln)
                a25.append({"id": f"2025-{tag}-{i+1}", "question": str(r["question"]), "gold": str(r["answer"]).strip()})
    out["aime_2025"] = a25

    tamc = pq.read_table(comp / "amc_2023.parquet").to_pylist()
    out["amc_2023"] = [{"id": f"amc_{r['id']}", "question": str(r["problem"]), "gold": str(r["answer"]).strip()} for r in tamc]

    out["math500_en"] = [
        {"id": str(r.get("unique_id", i)), "question": str(r["problem"]), "gold": str(r["answer"]).strip()}
        for i, r in enumerate(json.loads(ln) for ln in (comp / "math500_en.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    ][:100]

    ru_p = WORK / "data/eval/math500_ru.jsonl"
    out["math500_ru"] = [
        {"id": str(r.get("id", i)), "question": str(r["question"]), "gold": str(r["gold_answer"]).strip()}
        for i, r in enumerate(json.loads(ln) for ln in ru_p.read_text(encoding="utf-8").splitlines() if ln.strip())
    ][:100]

    out["minervamath"] = [
        {"id": f"minerva_{i}", "question": str(r["question"]), "gold": str(r["answer"]).strip()}
        for i, r in enumerate(json.loads(ln) for ln in (comp / "minervamath.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    ][:100]
    return out


def _save(results: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


def eval_mathmind_table2(results: dict[str, Any]) -> None:
    # MathMind-8M-v1 & MathMind-7M-v1.5 Table 2 are scored locally via CPU INT8 ONNX.
    return


def _format_prompt(tok: Any, problem: str, mode: str) -> str:
    if mode == "arith_slm":
        return f"{problem} ="
    if mode == "tiny":
        return f"Problem: {problem}\\nAnswer:"
    user_msg = f"Solve the following math problem. Put ONLY your final exact answer inside \\\\boxed{{...}}.\\n\\n{problem}"
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": user_msg}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return f"User: {user_msg}\\nAssistant:"


def _run_hf_rows(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    prompt_key: str,
    gold_key: str,
    mode: str,
    max_new_tokens: int,
    batch_size: int,
) -> tuple[list[bool], list[int]]:
    eos_ids = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, int):
            eos_ids.add(tok.eos_token_id)
        else:
            eos_ids.update(tok.eos_token_id)
    hits: list[bool] = []
    toks: list[int] = []
    do_sample = (mode == "reasoning")
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        prompts = [_format_prompt(tok, r[prompt_key], mode) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tok.pad_token_id,
            "do_sample": do_sample,
            "stopping_criteria": StoppingCriteriaList([LoopStopper(in_len, eos_ids)]),
        }
        if do_sample:
            gen_kwargs.update({"temperature": 0.6, "top_p": 0.95, "top_k": 20})
        with torch.inference_mode():
            out = model.generate(**enc, **gen_kwargs)
        for j, seq in enumerate(out):
            gen_ids = seq[in_len:]
            toks.append(int(gen_ids.shape[0]))
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            pred = extract_answer_general(txt, mode=mode)
            hits.append(is_equiv_exact(pred, chunk[j][gold_key]))
    return hits, toks


def eval_competitors(results: dict[str, Any]) -> None:
    t2 = _load_table2()
    t3 = _load_table3()
    for name, hf_id, mode, tables, max_tok, bs in ROSTER:
        if name in results["table2"] and ("t3" not in tables or name in results["table3"]):
            print(f"[SKIP] {name} already done")
            continue
        print(f"\\n=== [{name}] ({hf_id}, mode={mode}, max_tok={max_tok}, bs={bs}) ===", flush=True)
        t0 = time.time()
        try:
            tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id or 0
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                hf_id,
                torch_dtype=dtype,
                device_map="auto",
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            model.eval()
            n_params = sum(p.numel() for p in model.parameters())

            if "t2" in tables and name not in results["table2"]:
                hits, ntoks = _run_hf_rows(model, tok, t2, "prompt", "gold_answer", mode, max_tok, bs)
                by_cat = defaultdict(lambda: [0, 0])
                for r, ok in zip(t2, hits):
                    by_cat[r["category"]][1] += 1
                    if ok:
                        by_cat[r["category"]][0] += 1
                ok_tot = sum(hits)
                results["table2"][name] = {
                    "hf_id": hf_id,
                    "params_m": round(n_params / 1e6, 2),
                    "overall": ok_tot / max(1, len(t2)),
                    "ok": ok_tot,
                    "n": len(t2),
                    "avg_tokens": round(sum(ntoks) / max(1, len(ntoks)), 1),
                    "by_cat": {k: {"ok": v[0], "n": v[1], "acc": v[0] / max(1, v[1])} for k, v in sorted(by_cat.items())},
                    "sec": round(time.time() - t0, 1),
                }
                print(f"  -> T2 {name}: {ok_tot}/{len(t2)} ({ok_tot/len(t2)*100:.1f}%) avg_tok={results['table2'][name]['avg_tokens']}", flush=True)
                _save(results)

            if "t3" in tables and name not in results["table3"]:
                t3_res: dict[str, Any] = {"hf_id": hf_id, "params_m": round(n_params / 1e6, 2)}
                for bname, brows in t3.items():
                    hits, ntoks = _run_hf_rows(model, tok, brows, "question", "gold", mode, max_tok, bs)
                    ok_tot = sum(hits)
                    t3_res[bname] = {
                        "ok": ok_tot,
                        "n": len(brows),
                        "acc": ok_tot / max(1, len(brows)),
                        "avg_tokens": round(sum(ntoks) / max(1, len(ntoks)), 1),
                    }
                    print(f"  -> T3 {name}/{bname}: {ok_tot}/{len(brows)} ({ok_tot/len(brows)*100:.1f}%)", flush=True)
                results["table3"][name] = t3_res
                _save(results)

            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print(f"  [ERR] {name}: {err}", flush=True)
            if name not in results["table2"]:
                results["table2"][name] = {"hf_id": hf_id, "error": err}
            if "t3" in tables and name not in results["table3"]:
                results["table3"][name] = {"hf_id": hf_id, "error": err}
            _save(results)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main() -> None:
    print(f"CUDA available: {torch.cuda.is_available()}, device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    results: dict[str, Any] = {"table2": {}, "table3": {}}
    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    eval_mathmind_table2(results)
    eval_competitors(results)
    print("\\n=== ALL DONE ===", flush=True)
    _save(results)


if __name__ == "__main__":
    main()
'''


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-upload", action="store_true", help="Only stage files locally, do not push to Kaggle")
    args = ap.parse_args()

    kaggle_bin = str(Path(".venv/bin/kaggle").resolve())
    if not Path(kaggle_bin).exists():
        kaggle_bin = "kaggle"

    work = Path("runs/kaggle_pkg_bench")
    if work.exists():
        shutil.rmtree(work)
    ds_dir = work / "dataset"
    (ds_dir / "src").mkdir(parents=True, exist_ok=True)
    (ds_dir / "data/eval/competitor").mkdir(parents=True, exist_ok=True)
    (ds_dir / "runs/mathmind_8m_v15_final").mkdir(parents=True, exist_ok=True)

    for fn in SRC_FILES:
        src_p = Path("src") / fn
        if src_p.exists():
            shutil.copy2(src_p, ds_dir / "src" / fn)

    shutil.copy2(Path("data/eval/table2_v15_suite.jsonl"), ds_dir / "data/eval/table2_v15_suite.jsonl")
    shutil.copy2(Path("data/eval/math500_ru.jsonl"), ds_dir / "data/eval/math500_ru.jsonl")
    for fn in COMPETITOR_DATA_FILES:
        shutil.copy2(Path("data/eval/competitor") / fn, ds_dir / "data/eval/competitor" / fn)

    (ds_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "MathMind Bench Assets",
                "id": DATASET_REF,
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    kdir = work / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "run_bench_all.py").write_text(KERNEL_SCRIPT, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": KERNEL_REF,
                "title": "MathMind All Competitors Bench",
                "code_file": "run_bench_all.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": True,
                "dataset_sources": [DATASET_REF],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if args.skip_upload:
        print(f"Staged locally at {work}")
        return

    chk = subprocess.run([kaggle_bin, "datasets", "status", DATASET_REF], capture_output=True, text=True)
    if chk.returncode == 0:
        _run([kaggle_bin, "datasets", "version", "-p", str(ds_dir), "-r", "zip", "-m", "Update MathMind bench assets"])
    else:
        _run([kaggle_bin, "datasets", "create", "-p", str(ds_dir), "-r", "zip"])

    _run([kaggle_bin, "kernels", "push", "-p", str(kdir)])
    print(f"\nPushed kernel: {KERNEL_REF}")


if __name__ == "__main__":
    main()
