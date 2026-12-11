"""Tests for M4: marginal greedy search correctness, guard infeasibility, realized_r, and determinism."""

import sys
from pathlib import Path

import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blgm import BLGMConfig, apply
from blgm.schedule.search import greedy_search_abstract, run_marginal_greedy_search


def test_m4_abstract_greedy_reproduces_hand_optimum():
    """With separable KL and cost, greedy search must match hand-computed optimum."""
    # 2 layers, max r=2 per layer, step_delta=1.
    # Layer 0: kl_cost=0.1/merge, time_saved=2.0/merge -> ratio = 20.0
    # Layer 1: kl_cost=0.2/merge, time_saved=1.0/merge -> ratio = 5.0
    # Greedy must pick layer 0 twice first, then layer 1 twice.
    def eval_fn(r_cand, changed_l):
        realized = [min(r_cand[0], 2), min(r_cand[1], 2)]
        kl = 0.1 * realized[0] + 0.2 * realized[1]
        cost = 10.0 - (2.0 * realized[0] + 1.0 * realized[1])
        return realized, kl, cost

    traj = greedy_search_abstract(num_layers=2, step_delta=1, eval_fn=eval_fn)
    steps = [pt["r"] for pt in traj]
    assert steps == [
        [0, 0],
        [1, 0],
        [2, 0],
        [2, 1],
        [2, 2],
    ]


def test_m4_guard_blocked_layer_marked_infeasible():
    """A layer where protect_p forces r_eff=0 must be marked infeasible."""
    torch.manual_seed(0)
    # protect_p=0.55 on 196 patches -> P=108 > na=98 -> r_eff=0 at every layer!
    cfg = BLGMConfig(r=0, window=7, protect_p=0.55, guard_start_layer=0)
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()
    imgs = torch.randn(2, 3, 224, 224)
    res = run_marginal_greedy_search(
        model=model,
        cfg=cfg,
        images=imgs,
        lut=None,
        step_delta=2,
        objective="flops",
        max_steps=3,
        verbose=False,
    )
    # No step can be accepted because all layers are guard-blocked
    assert len(res["trajectory"]) == 1
    assert res["trajectory"][0]["r"] == [0] * len(model.blocks)


def test_m4_saved_schedule_realized_r_and_determinism():
    """Saved schedule's realized_r matches fresh inference, and two runs are identical."""
    torch.manual_seed(7)
    cfg = BLGMConfig(r=0, window=7, reuse_k=2, reuse_mode="rescore", protect_p=0.1)
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()
    imgs = torch.randn(4, 3, 224, 224)

    res1 = run_marginal_greedy_search(
        model=model, cfg=cfg, images=imgs, step_delta=4, objective="flops", max_steps=4, verbose=False
    )
    res2 = run_marginal_greedy_search(
        model=model, cfg=cfg, images=imgs, step_delta=4, objective="flops", max_steps=4, verbose=False
    )
    t1 = [{k: v for k, v in pt.items() if k != "step_time_s"} for pt in res1["trajectory"]]
    t2 = [{k: v for k, v in pt.items() if k != "step_time_s"} for pt in res2["trajectory"]]
    assert t1 == t2

    final_r = res1["trajectory"][-1]["r"]
    model._blgm_info["cfg"].r = final_r
    with torch.inference_mode():
        _ = model(imgs)
    assert model._blgm_info["state"].realized_r == final_r
