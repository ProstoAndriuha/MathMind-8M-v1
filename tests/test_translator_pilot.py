"""Unit tests for src/translator_pilot.py (GSM8K EN+RU -> IR v0.1 SSA converter)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.ir_v01 import equiv_sympy, execute_ir
from src.translator_pilot import (
    convert_gsm8k_to_ir,
    decontamination_report,
    extract_gold_answer,
    normalize_calc_expr,
)


def test_extract_gold_answer_variants():
    assert extract_gold_answer("foo\n#### 72")[1] == "72"
    assert extract_gold_answer("foo\n#### $1,250.50")[1] == "1250.50"
    assert extract_gold_answer("foo\n#### .5")[1] == "0.5"
    assert extract_gold_answer("foo\n#### -15%")[1] == "-15"
    assert extract_gold_answer("no marker here")[1] is None


def test_normalize_calc_expr_ru_and_en_quirks():
    # RU decimal commas & space/NBSP thousand separators & zero-width space
    assert normalize_calc_expr("180*0,20") == "180*0.20"
    assert normalize_calc_expr("5*2,5") == "5*2.5"
    assert normalize_calc_expr("30 000 * .9") == "30000 * 0.9"
    assert normalize_calc_expr("30\u00a0000+4500") == "30000+4500"
    assert normalize_calc_expr("6000/24 \u200b\u200b") == "6000/24"
    # EN thousand separators, unicode ops, percentages, implicit mult
    assert normalize_calc_expr("1,200 × 2 ÷ 3 − 100") == "1200 * 2 / 3 - 100"
    assert normalize_calc_expr("80 * 25%") == "80 * (25 / 100)"
    assert normalize_calc_expr("2(3+4)") == "2 * (3+4)"


def test_convert_gsm8k_en_ssa_chain():
    q = (
        "Natalia sold clips to 48 of her friends in April, and then she sold half "
        "as many clips in May. How many clips did Natalia sell altogether?"
    )
    a = (
        "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
        "Natalia sold 48+24 = <<48+24=72>>72 clips altogether.\n"
        "#### 72"
    )
    out = convert_gsm8k_to_ir(q, a)
    assert out.ok, out.reason
    assert out.num_regs == 2
    assert "let t0 = 48/2" in out.ir_text
    assert "let t1 = 48+t0" in out.ir_text
    assert "eval(t1)" in out.ir_text
    res = execute_ir(out.ir_text)
    assert res.status == "OK" and equiv_sympy(res.value, 72)


def test_convert_gsm8k_ru_percent_and_decimal_comma():
    q = (
        "Винный магазин использует 90 кг винограда каждые 6 месяцев. "
        "Он увеличил производство на 20 процентов. Сколько за год?"
    )
    a = (
        "90*2 = <<90*2=180>>180.\n"
        "180*0,20 = <<180*0,20=36>>36.\n"
        "180+36 = <<180+36=216>>216.\n"
        "#### 216"
    )
    out = convert_gsm8k_to_ir(q, a)
    assert out.ok, out.reason
    assert out.features["has_percent"] is True
    assert out.num_regs == 3
    res = execute_ir(out.ir_text)
    assert res.status == "OK" and equiv_sympy(res.value, 216)


def test_convert_gsm8k_failure_modes():
    out_no_ann = convert_gsm8k_to_ir("Find x.", "4x = 20 so x = 5.\n#### 5")
    assert not out_no_ann.ok and out_no_ann.reason == "NO_ANNOTATIONS"

    out_mismatch = convert_gsm8k_to_ir(
        "Buy 2 items.", "2*5 = <<2*5=10>>10.\nThen add 3 to get 13.\n#### 13"
    )
    assert not out_mismatch.ok and out_mismatch.reason == "LAST_STEP_MISMATCH_GOLD"


def test_decontamination_report_detects_overlap():
    dev = [
        {
            "question": "Alice has 10 apples and buys 5 more apples today at the market.",
            "ir_text": "<ir>\nlet t0 = 10 + 5\neval(t0)\n</ir>",
        }
    ]
    clean_test = [
        {
            "question": "Bob drove 120 miles in 3 hours on a sunny highway trip.",
            "ir_text": "<ir>\nlet t0 = 120 / 3\neval(t0)\n</ir>",
        }
    ]
    dirty_test = [
        {
            "question": "Alice has 10 apples and buys 5 more apples today at the market!",
            "ir_text": "<ir>\nlet t0 = 10 + 5\neval(t0)\n</ir>",
        }
    ]
    rep_clean = decontamination_report(dev, clean_test)
    assert rep_clean["clean"] is True
    assert rep_clean["exact_question_overlap"] == 0

    rep_dirty = decontamination_report(dev, dirty_test)
    assert rep_dirty["clean"] is False
    assert rep_dirty["exact_question_overlap"] == 1
    assert rep_dirty["canonical_ir_hash_overlap"] == 1


def test_sealed_test_checksum_integrity():
    sha_file = Path("data/pilot/sealed_test.sha256")
    test_file = Path("data/pilot/gsm8k_pilot_sealed_test.jsonl")
    if sha_file.exists() and test_file.exists():
        expected = sha_file.read_text(encoding="utf-8").split()[0]
        actual = hashlib.sha256(test_file.read_bytes()).hexdigest()
        assert actual == expected


def test_ir_grammars_allow_optional_operator_whitespace():
    from src.ir_v01 import IR_GBNF, IR_LARK

    assert 'ws         ::= [ ]?' in IR_GBNF
    assert 'WS: / ?/' in IR_LARK


def test_synthetic_data_generator_all_verified():
    from src.translator_data import generate_synthetic_examples

    items = generate_synthetic_examples(40, seed=123)
    assert len(items) == 40
    for item in items:
        res = execute_ir(item["ir_text"])
        assert res.status in ("OK", "MISSING_DATA", "CONFLICT_DATA", "UNSUPPORTED"), item
