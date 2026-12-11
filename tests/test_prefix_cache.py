"""Tests for M3: prefix cache exactness across schedules, guard, and reuse."""

import sys
from pathlib import Path

import pytest
import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blgm import BLGMConfig, apply
from blgm.schedule.prefix_cache import build_prefix_cache, forward_from_prefix


@pytest.mark.parametrize("protect_p", [0.0, 0.1])
@pytest.mark.parametrize("reuse_k", [1, 3])
@pytest.mark.parametrize("reuse_mode", ["cached", "rescore"])
def test_m3_prefix_cache_exactness(protect_p: float, reuse_k: int, reuse_mode: str):
    """Prefix-resumed logits must match full-forward logits (< 1e-5) for any start layer."""
    torch.manual_seed(42)
    base_sched = [4, 0, 6, 2, 8, 0, 4, 4, 2, 0, 2, 0]
    cand_sched = [4, 0, 6, 2, 8, 4, 4, 4, 2, 0, 2, 0]  # modified at layer 5

    cfg = BLGMConfig(
        r=base_sched,
        window=7,
        protect_p=protect_p,
        guard_start_layer=0,
        reuse_k=reuse_k,
        reuse_mode=reuse_mode,
    )
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()

    x = torch.randn(4, 3, 224, 224)
    cache = build_prefix_cache(model, x, base_sched)

    # Modify at layer 5 and compare prefix-resumed vs full forward
    logits_prefix, r_prefix, tc_prefix = forward_from_prefix(
        model, cache, start_layer=5, r_schedule=cand_sched
    )

    model._blgm_info["cfg"].r = cand_sched
    with torch.inference_mode():
        logits_full = model(x)
    st_full = model._blgm_info["state"]

    max_diff = (logits_prefix - logits_full).abs().max().item()
    assert max_diff < 1e-5, f"Prefix cache mismatch: max_diff={max_diff}"
    assert r_prefix == st_full.realized_r
    assert tc_prefix == st_full.token_counts
