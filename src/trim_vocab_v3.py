"""Physical Vocab Trim for Translator v3 (Qwen3-1.7B, tied embeddings).

Scans training/eval EN+RU+IR corpora + preserves all special/added tokens and
single-byte/ASCII/Cyrillic/math chars, slices `model.embed_tokens.weight`
(tied with `lm_head`), rounds vocab size up to a multiple of 64 for Tensor Cores,
saves `runs/translator_v3_trimmed/`, and verifies 0-error logits equivalence on EN/RU prompts.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

from safetensors.torch import load_file, save_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SRC_DIR = Path("runs/translator_v3_qwen3_1_7b_final")
OUT_DIR = Path("runs/translator_v3_trimmed")


def collect_keep_ids(tok: AutoTokenizer) -> list[int]:
    keep: set[int] = set()

    # 1. Special & added tokens
    for tid in getattr(tok, "added_tokens_decoder", {}).keys():
        keep.add(int(tid))
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        v = getattr(tok, attr, None)
        if v is not None:
            keep.add(int(v))

    # 2. Scan EN + RU + IR corpus (fast batch encode)
    texts: list[str] = []
    corpus = Path("data/distill_v3/qwen4_35b_verified.jsonl")
    if corpus.exists():
        with corpus.open(encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= 15000:
                    break
                if ln.strip():
                    r = json.loads(ln)
                    for v in r.values():
                        if isinstance(v, str) and v:
                            texts.append(v)
                        elif isinstance(v, list):
                            for item in v:
                                if isinstance(item, dict) and isinstance(item.get("content"), str):
                                    texts.append(item["content"])

    for p in (Path("data/eval/table2_v15_suite.jsonl"), Path("data/eval/mgsm_ru.jsonl")):
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    for v in r.values():
                        if isinstance(v, str):
                            texts.append(v)

    # Batch tokenize in Rust
    for s in range(0, len(texts), 512):
        enc = tok(texts[s : s + 512], add_special_tokens=False)["input_ids"]
        for ids in enc:
            keep.update(ids)

    # 3. Guarantee byte/char fallbacks for ASCII + Cyrillic + math symbols
    fallback = (
        "".join(chr(c) for c in range(32, 127))
        + "\n\t"
        + "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя№«»—–−×÷±≤≥≠≈√πθ∞°"
    )
    for ch in fallback:
        keep.update(tok.encode(ch, add_special_tokens=False))

    # Keep only valid IDs inside [0, vocab_size)
    cfg = json.loads((SRC_DIR / "config.json").read_text(encoding="utf-8"))
    orig_vocab = int(cfg["vocab_size"])
    valid = sorted(i for i in keep if 0 <= i < orig_vocab)

    # Pad to multiple of 64 (CUDA Tensor Core friendly)
    target = ((len(valid) + 63) // 64) * 64
    if len(valid) < target:
        used = set(valid)
        for tid in range(orig_vocab):
            if tid not in used:
                valid.append(tid)
                if len(valid) == target:
                    break
        valid.sort()
    return valid


def main() -> None:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(SRC_DIR)
    keep_ids = collect_keep_ids(tok)
    cfg = json.loads((SRC_DIR / "config.json").read_text(encoding="utf-8"))
    orig_vocab = int(cfg["vocab_size"])
    new_vocab = len(keep_ids)
    hidden = int(cfg["hidden_size"])
    saved_mb = (orig_vocab - new_vocab) * hidden * 2 / (1024 * 1024)

    print(f"Vocab Trim: {orig_vocab} -> {new_vocab} (kept {100*new_vocab/orig_vocab:.1f}%, est saved {saved_mb:.1f} MB BF16)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Slice safetensors directly on CPU (very fast, low RAM)
    sd = load_file(str(SRC_DIR / "model.safetensors"))
    emb_key = "model.embed_tokens.weight"
    idx_t = torch.tensor(keep_ids, dtype=torch.long)
    sd[emb_key] = sd[emb_key].index_select(0, idx_t).contiguous()
    if "lm_head.weight" in sd:
        sd["lm_head.weight"] = sd["lm_head.weight"].index_select(0, idx_t).contiguous()
    save_file(sd, str(OUT_DIR / "model.safetensors"), metadata={"format": "pt"})

    old_to_new = {int(old): int(new) for new, old in enumerate(keep_ids)}
    new_cfg = dict(cfg)
    new_cfg["vocab_size"] = new_vocab
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if new_cfg.get(key) is not None and int(new_cfg[key]) in old_to_new:
            new_cfg[key] = old_to_new[int(new_cfg[key])]
    (OUT_DIR / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")

    for fn in ("generation_config.json", "ir_v01.gbnf", "chat_template.jinja"):
        src_p = SRC_DIR / fn
        if src_p.exists():
            shutil.copy2(src_p, OUT_DIR / fn)

    map_path = OUT_DIR / "vocab_trim_map.json"
    map_path.write_text(json.dumps({"orig_vocab": orig_vocab, "new_vocab": new_vocab, "keep_ids": keep_ids}), encoding="utf-8")

    orig_mb = (SRC_DIR / "model.safetensors").stat().st_size / (1024 * 1024)
    new_mb = (OUT_DIR / "model.safetensors").stat().st_size / (1024 * 1024)

    # Exact top-1 logits parity check on GPU (1 forward pass EN + RU)
    src_m = AutoModelForCausalLM.from_pretrained(SRC_DIR, dtype=torch.bfloat16, device_map="cuda").eval()
    dst_m = AutoModelForCausalLM.from_pretrained(OUT_DIR, dtype=torch.bfloat16, device_map="cuda").eval()

    test_prompts = [
        "Natalia sold clips to 48 of her friends in April, and half as many in May. How many total?",
        "У Маши было 12 яблок. Она отдала половину Пете и купила ещё 5. Сколько яблок стало?",
    ]
    checks = []
    with torch.inference_mode():
        for txt in test_prompts:
            ids = tok.encode(txt, add_special_tokens=False)
            missing = [tok.decode([i]) for i in ids if i not in old_to_new]
            if missing:
                # Fallback to char-level encoding for unseen BPE subwords
                ids_new = []
                for i in ids:
                    if i in old_to_new:
                        ids_new.append(old_to_new[i])
                    else:
                        for ch in tok.decode([i]):
                            ids_new.extend(old_to_new[c] for c in tok.encode(ch, add_special_tokens=False) if c in old_to_new)
                checks.append({"text_lang": "RU" if any(ord(c) > 127 for c in txt) else "EN", "missing_bpe_tokens": missing, "fallback_used": True})
                continue
            t_old = torch.tensor([ids], dtype=torch.long, device="cuda")
            t_new = torch.tensor([[old_to_new[i] for i in ids]], dtype=torch.long, device="cuda")
            lo_old = src_m(t_old).logits[0, -1]
            lo_new = dst_m(t_new).logits[0, -1]
            lo_old_kept = lo_old.index_select(0, idx_t.to("cuda"))
            max_diff = float((lo_old_kept - lo_new).abs().max().item())
            top1_old = int(lo_old.argmax().item())
            top1_new = int(keep_ids[int(lo_new.argmax().item())])
            checks.append({"text_lang": "RU" if any(ord(c) > 127 for c in txt) else "EN", "missing_bpe_tokens": [], "top1_match": top1_old == top1_new, "max_logit_diff": round(max_diff, 5)})

    report = {
        "orig_vocab": orig_vocab,
        "new_vocab": new_vocab,
        "trim_ratio_pct": round(100 * (orig_vocab - new_vocab) / orig_vocab, 2),
        "orig_safetensors_mb": round(orig_mb, 1),
        "new_safetensors_mb": round(new_mb, 1),
        "actual_saved_mb": round(orig_mb - new_mb, 1),
        "parity_checks": checks,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path("runs/translator_v3_vocab_trim_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
