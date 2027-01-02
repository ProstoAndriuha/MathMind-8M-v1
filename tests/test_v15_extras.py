"""Unit tests for Wave 5 extra domains, PLR curriculum, SAM optimizer, Self-PRM/CRC, and ACT router."""

from __future__ import annotations

import math
import random

import torch

from src.v15_self_prm import ACTHaltingRouter, ConformalRiskGate, SelfPRMHead
from src.v15_wave5_extras import (
    PLRCurriculum,
    SAMOptimizer,
    gen_comb_trace,
    gen_lcm_trace,
    gen_poly_deriv_eval_trace,
)


def test_wave5_extra_domains() -> None:
    rng = random.Random(77)
    for _ in range(30):
        t_lcm = gen_lcm_trace(rng)
        a, b = (int(x) for x in t_lcm.expr[len("lcm(") : -1].split(","))
        assert t_lcm.answer == math.lcm(a, b)

        t_comb = gen_comb_trace(rng)
        n, k = (int(x) for x in t_comb.expr[len("comb(") : -1].split(","))
        assert t_comb.answer == math.comb(n, k)

        t_diff = gen_poly_deriv_eval_trace(rng)
        assert isinstance(t_diff.answer, int)
        assert len(t_diff.steps) == 4


def test_plr_curriculum_frontier_boost() -> None:
    plr = PLRCurriculum(
        buckets=["easy", "frontier", "hard"],
        base_weights={"easy": 1 / 3, "frontier": 1 / 3, "hard": 1 / 3},
    )
    for _ in range(20):
        plr.update("easy", 0.99)
        plr.update("frontier", 0.55)
        plr.update("hard", 0.05)
    ws = dict(zip(plr.buckets, plr.weights()))
    assert abs(sum(ws.values()) - 1.0) < 1e-6
    assert ws["frontier"] > ws["easy"]
    assert ws["frontier"] > ws["hard"]


def test_sam_optimizer_two_step() -> None:
    w = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    base = torch.optim.SGD([w], lr=0.1)
    sam = SAMOptimizer(base, rho=0.05)

    loss1 = (w**2).sum()
    loss1.backward()
    gnorm = sam.first_step()
    assert gnorm > 0.0

    loss2 = (w**2).sum()
    loss2.backward()
    sam.second_step()
    assert float(w.norm().item()) < float(torch.tensor([2.0, -3.0]).norm().item())


def test_self_prm_crc_and_act_router() -> None:
    prm = SelfPRMHead(d_model=32)
    h = torch.randn(4, 10, 32)
    logits = prm(h)
    assert logits.shape == (4, 10)
    labels = torch.randint(0, 2, (4, 10)).float()
    loss = prm.loss(logits, labels)
    assert float(loss.item()) >= 0.0

    gate = ConformalRiskGate(alpha_fast=0.05, alpha_abstain=0.5)
    probs = [0.99, 0.95, 0.92, 0.90, 0.85, 0.70, 0.50, 0.30, 0.20, 0.10]
    corrects = [True, True, True, True, True, False, True, False, False, False]
    gate.calibrate(probs, corrects)
    assert gate.route(0.95) == "greedy"
    assert gate.route(0.05) == "uncertain"

    router = ACTHaltingRouter(d_model=32)
    p = router(h)
    assert p.shape == (4,)
    cum = torch.zeros(4)
    new_cum, halt_mask = router.should_halt(p, cum, threshold=0.9)
    assert new_cum.shape == (4,) and halt_mask.dtype == torch.bool
