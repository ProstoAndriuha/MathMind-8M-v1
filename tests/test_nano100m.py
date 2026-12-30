"""Unit and llama.cpp parity tests for Vek-100M architecture, packing, tokenizer, Jinja, and GGUF export."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import gguf
import pytest
import torch

from nano100m.config import NanoConfig
from nano100m.export_gguf import export_to_gguf
from nano100m.model import (
    Nano100M,
    apply_qk_clip_,
    build_document_causal_mask,
    compute_packed_position_ids,
)
from nano100m.tokenizer import (
    CHAT_TEMPLATE,
    EOS_ID,
    IDEFICS_IMAGE_ID,
    SPECIAL_TOKENS,
    extract_gguf_vocab,
    normalize_ro_text,
    train_bpe_tokenizer,
)

LLAMA_TOKENIZE = Path("/home/prostolinux/.local/opt/llama.cpp/llama-tokenize")


def test_default_100m_param_budget() -> None:
    cfg = NanoConfig(mtp_depth=2)
    with torch.device("meta"):
        model = Nano100M(cfg)
    n_infer = model.count_parameters(include_mtp=False)
    n_train = model.count_parameters(include_mtp=True)
    assert 98_000_000 <= n_infer <= 100_000_000, f"Unexpected infer params: {n_infer}"
    assert n_train > n_infer


def test_forward_mtp_zloss_and_backward() -> None:
    cfg = NanoConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=192,
        max_seq_len=64,
        mtp_depth=2,
        z_loss_weight=1e-4,
    )
    model = Nano100M(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(x, labels=x, compute_mtp=True)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.ce_loss is not None and torch.isfinite(out.ce_loss)
    assert out.mtp_loss is not None and out.mtp_loss.item() > 0.0
    assert out.z_loss is not None and out.z_loss.item() > 0.0
    out.loss.backward()
    assert model.token_embd.weight.grad is not None


def test_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(0)
    cfg = NanoConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        mtp_depth=0,
    )
    model = Nano100M(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 12))

    with torch.no_grad():
        full_logits = model(x, use_cache=False, compute_mtp=False).logits

        # Prefill 7 tokens, then decode 1 by 1, plus a 2-token chunk.
        out1 = model(x[:, :7], use_cache=True, compute_mtp=False)
        caches = out1.kv_caches
        assert torch.allclose(full_logits[:, :7], out1.logits, atol=1e-5)

        out2 = model(x[:, 7:9], kv_caches=caches, use_cache=True, compute_mtp=False)
        caches = out2.kv_caches
        assert torch.allclose(full_logits[:, 7:9], out2.logits, atol=1e-5)

        for pos in range(9, 12):
            out_step = model(x[:, pos : pos + 1], kv_caches=caches, use_cache=True, compute_mtp=False)
            caches = out_step.kv_caches
            assert torch.allclose(full_logits[:, pos : pos + 1], out_step.logits, atol=1e-5)


def test_sequence_packing_matches_unpacked() -> None:
    torch.manual_seed(7)
    cfg = NanoConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        mtp_depth=0,
    )
    model = Nano100M(cfg).eval()

    doc_a = torch.randint(0, cfg.vocab_size, (1, 5))
    doc_b = torch.randint(0, cfg.vocab_size, (1, 7))
    packed = torch.cat([doc_a, doc_b], dim=1)
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

    pos_ids = compute_packed_position_ids(doc_ids)
    assert pos_ids.tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6]]
    mask = build_document_causal_mask(doc_ids)
    assert not mask[0, 0, 5:, :5].any()  # zero cross-document attention

    with torch.no_grad():
        logits_a = model(doc_a, compute_mtp=False).logits
        logits_b = model(doc_b, compute_mtp=False).logits
        out_packed = model(packed, labels=packed, document_ids=doc_ids, compute_mtp=False)

    assert torch.allclose(out_packed.logits[:, :5], logits_a, atol=1e-5)
    assert torch.allclose(out_packed.logits[:, 5:], logits_b, atol=1e-5)

    # Cross-document boundary label must be ignored so packed loss matches weighted average of unpacked losses.
    loss_a = model(doc_a, labels=doc_a, compute_mtp=False).ce_loss
    loss_b = model(doc_b, labels=doc_b, compute_mtp=False).ce_loss
    assert loss_a is not None and loss_b is not None and out_packed.ce_loss is not None
    expected_ce = (loss_a * 4 + loss_b * 6) / 10.0
    assert torch.allclose(out_packed.ce_loss, expected_ce, atol=1e-5)


def test_param_groups_and_adaptive_qk_clip() -> None:
    cfg = NanoConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        mtp_depth=0,
    )
    model = Nano100M(cfg)
    groups = model.param_groups()
    assert len(groups["adamw_emb"]) == 1
    assert groups["adamw_emb"][0] is model.token_embd.weight
    assert all(p.ndim == 2 for p in groups["muon_2d"])
    assert all(p.ndim == 1 for p in groups["adamw_1d"])
    total_grouped = sum(len(v) for v in groups.values())
    assert total_grouped == len(list(model.parameters()))

    # QK-Clip should be a no-op below tau and rescale only offending layers above tau.
    q0_before = model.layers[0].attn.wq.weight.clone()
    q1_before = model.layers[1].attn.wq.weight.clone()
    k1_before = model.layers[1].attn.wk.weight.clone()

    assert apply_qk_clip_(model, [50.0, 99.9], tau=100.0, alpha=0.5) == 0
    assert torch.equal(model.layers[0].attn.wq.weight, q0_before)

    clipped = apply_qk_clip_(model, [80.0, 200.0], tau=100.0, alpha=0.5)
    assert clipped == 1
    assert torch.equal(model.layers[0].attn.wq.weight, q0_before)
    scale = (100.0 / 200.0) ** 0.5
    assert torch.allclose(model.layers[1].attn.wq.weight, q1_before * scale, atol=1e-6)
    assert torch.allclose(model.layers[1].attn.wk.weight, k1_before * scale, atol=1e-6)


def test_tokenizer_ro_digits_specials_jinja_and_gguf_export(tmp_path: Path) -> None:
    # Romanian pipeline normalization (NFC + legacy cedilla ş/ţ -> comma-below ș/ț).
    assert normalize_ro_text("Ştiinţă şi ţară") == "Știință și țară"
    assert SPECIAL_TOKENS[IDEFICS_IMAGE_ID] == "<image>"
    assert len(SPECIAL_TOKENS) == 32

    corpus = [
        "Привет мир! 12345 + 67890 = 80235.",
        "Hello world! def f(x): return x * 2",
        normalize_ro_text("Bună ziua! Ştiinţă şi ţară, ă â î ș ț."),
        "<|im_start|>user\nTest<|im_end|><think>step</think><tool_call>{}</tool_call><|image|><image>",
    ] * 20
    tok_path = tmp_path / "tokenizer.json"
    tok = train_bpe_tokenizer(corpus, vocab_size=512, min_frequency=1, out_path=tok_path)

    for idx, sp in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(sp) == idx

    # Digits must be split individually (single-digit tokens).
    enc_digits = tok.encode("90817")
    assert len(enc_digits.ids) == 5

    # Export tiny model and verify GGUF header, chat_template, base EOS option, and MTP stripping.
    cfg = NanoConfig(
        vocab_size=512,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
        mtp_depth=2,
    )
    model = Nano100M(cfg).eval()
    gguf_path = tmp_path / "tiny.gguf"
    export_to_gguf(model, tok_path, gguf_path, dtype="f16", eos_token_id=EOS_ID)

    reader = gguf.GGUFReader(str(gguf_path))
    tensor_names = {t.name for t in reader.tensors}
    assert "token_embd.weight" in tensor_names
    assert "output_norm.weight" in tensor_names
    assert "output.weight" not in tensor_names  # tied embeddings
    assert "blk.0.attn_q.weight" in tensor_names
    assert "blk.1.ffn_down.weight" in tensor_names
    assert not any("mtp" in name for name in tensor_names)
    assert "<tools>" in CHAT_TEMPLATE and "<tool_call>" in CHAT_TEMPLATE and "<tool_response>" in CHAT_TEMPLATE

    tokens, types, _ = extract_gguf_vocab(tok_path, cfg.vocab_size)
    assert len(tokens) == cfg.vocab_size
    assert len(types) == cfg.vocab_size

    # Verify Jinja2 template renders tools, tool_calls, tool_response, and enable_thinking=False cleanly.
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment()
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    tmpl = env.from_string(CHAT_TEMPLATE)
    rendered = tmpl.render(
        messages=[
            {"role": "system", "content": "You are Vek."},
            {"role": "user", "content": "Search weather"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": "Bucharest weather"}}}],
            },
            {"role": "tool", "content": '{"temp": 18}'},
        ],
        tools=[{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert "<tools>" in rendered
    assert '<tool_call>\n{"name": "web_search", "arguments": {"query": "Bucharest weather"}}\n</tool_call>' in rendered
    assert "<|im_start|>user\n<tool_response>\n{\"temp\": 18}\n</tool_response><|im_end|>\n" in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think>\n</think>\n")


@pytest.mark.skipif(not LLAMA_TOKENIZE.exists(), reason="llama-tokenize binary not installed locally")
def test_llama_cpp_tokenizer_parity_en_ru_ro(tmp_path: Path) -> None:
    corpus = [
        "Привет мир! 12345 + 67890 = 80235.",
        "Hello world! def fib(n): return n",
        normalize_ro_text("Bună ziua! Știință și țară, ă â î ș ț. Moldova și România."),
        "<|im_start|>user\nTest<|im_end|><think>ok</think><tool_call>{}</tool_call><image>",
    ] * 30
    tok_path = tmp_path / "tokenizer.json"
    tok = train_bpe_tokenizer(corpus, vocab_size=1024, min_frequency=1, out_path=tok_path)

    cfg = NanoConfig(
        vocab_size=1024,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
        mtp_depth=0,
    )
    model = Nano100M(cfg).eval()
    gguf_path = tmp_path / "parity.gguf"
    export_to_gguf(model, tok_path, gguf_path, dtype="f16")

    probes = [
        "Привет мир! 2026 + 100 = 2126.",
        "Hello Vek-100M: def add(a, b): return a + b",
        "Bună ziua! Știință și țară, ă â î ș ț.",
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>{}</tool_call>",
    ]
    for text in probes:
        py_ids = tok.encode(text).ids
        proc = subprocess.run(
            [str(LLAMA_TOKENIZE), "-m", str(gguf_path), "--ids", "--no-bos", "-p", text],
            capture_output=True,
            text=True,
            check=True,
        )
        # llama-tokenize --ids prints a JSON list like "[12, 34, 56]" on stdout.
        llama_ids = json.loads(proc.stdout.strip().splitlines()[-1])
        assert llama_ids == py_ids, f"Parity mismatch on {text!r}: llama={llama_ids} vs py={py_ids}"
