"""Tests for Part A: relocation local search, budget mode, shift conservation, and determinism."""

import sys
from pathlib import Path

import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blgm import BLGMConfig, apply
from blgm.schedule.cost import analytic_schedule_gflops, token_counts_from_r
from blgm.schedule.local_search import local_search_abstract, run_relocation_local_search
from blgm.schedule.search import greedy_search_abstract


def test_a4_relocation_beats_add_only_greedy_on_separable_mock():
    """Local search must move merges earlier to find optimum where add-only greedy gets stuck."""
    # 2 layers, total merges capped at 2 (e.g. token floor).
    # Layer 0: dKL=0.5/merge, dCost=3.0/merge -> dCost/dKL = 6.0
    # Layer 1: dKL=0.1/merge, dCost=1.0/merge -> dCost/dKL = 10.0
    # Add-only greedy picks Layer 1 twice -> [0, 2] (cost=8.0, J=4.2 at lam=0.5).
    # Relocation local search shifts 1->0 twice -> [2, 0] (cost=4.0, J=3.0).
    def eval_fn(r_cand, earliest_l):
        r0, r1 = max(0, r_cand[0]), max(0, r_cand[1])
        if r0 + r1 > 2:
            # Exceeding total merge budget blocks the attempted addition
            if earliest_l == 0:
                r0 = max(0, 2 - r1)
            else:
                r1 = max(0, 2 - r0)
        realized = [r0, r1]
        kl = 0.5 * r0 + 0.1 * r1
        cost = 10.0 - (3.0 * r0 + 1.0 * r1)
        return realized, kl, cost

    greedy_traj = greedy_search_abstract(num_layers=2, step_delta=1, eval_fn=eval_fn)
    greedy_final = greedy_traj[-1]["r"]
    assert greedy_final == [0, 2], f"Expected greedy to get stuck at [0, 2], got {greedy_final}"

    local_traj = local_search_abstract(
        init_r=greedy_final,
        step_delta=1,
        eval_fn=eval_fn,
        mode="local",
        lam=0.5,
        max_rounds=10,
    )
    assert local_traj[-1]["r"] == [2, 0]
    assert local_traj[-1]["cost"] < greedy_traj[-1]["cost"]


def test_a4_budget_mode_respects_budget_and_shift_conserves_merges():
    """Budget mode never exceeds budget, and shift moves conserve total merge count."""
    torch.manual_seed(0)
    cfg = BLGMConfig(r=0, window=7, reuse_k=2, reuse_mode="rescore", protect_p=0.1)
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()
    imgs = torch.randn(4, 3, 224, 224)

    init_r = [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 0]
    budget_gflops = analytic_schedule_gflops(
        token_counts_from_r(197, init_r), model.embed_dim
    )

    res = run_relocation_local_search(
        model=model,
        cfg=cfg,
        images=imgs,
        init_r=init_r,
        lut=None,
        step_delta=2,
        objective="flops",
        mode="budget",
        budget=budget_gflops,
        max_rounds=3,
        verbose=False,
    )

    for pt in res["trajectory"]:
        assert pt["gflops"] <= budget_gflops + 1e-4
        if pt["move"].startswith("shift"):
            assert sum(pt["r"]) == sum(init_r)


def test_a4_local_search_determinism():
    """Two identical local search runs must produce identical trajectories."""
    torch.manual_seed(42)
    cfg = BLGMConfig(r=0, window=7, reuse_k=2, reuse_mode="rescore", protect_p=0.1)
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()
    imgs = torch.randn(4, 3, 224, 224)
    init_r = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0]

    r1 = run_relocation_local_search(
        model=model,
        cfg=cfg,
        images=imgs,
        init_r=init_r,
        objective="flops",
        mode="local",
        lam=1.0,
        max_rounds=2,
        verbose=False,
    )
    r2 = run_relocation_local_search(
        model=model,
        cfg=cfg,
        images=imgs,
        init_r=init_r,
        objective="flops",
        mode="local",
        lam=1.0,
        max_rounds=2,
        verbose=False,
    )

    t1 = [{k: v for k, v in pt.items() if k != "round_time_s"} for pt in r1["trajectory"]]
    t2 = [{k: v for k, v in pt.items() if k != "round_time_s"} for pt in r2["trajectory"]]
    assert t1 == t2
