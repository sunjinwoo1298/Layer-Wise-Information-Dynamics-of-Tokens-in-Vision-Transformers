"""Tests for M1 (realized_r, token_counts, r-list validation, analytic FLOPs) and M2 (LUT)."""

import sys
from pathlib import Path

import pytest
import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blgm import BLGMConfig, apply
from blgm.schedule.cost import analytic_schedule_gflops, token_counts_from_r
from blgm.schedule.latency_lut import LatencyLUT
from scripts.flops import analytic_vit_gflops


def test_m1_r_list_length_validation():
    """BLGMConfig.r list length must equal number of transformer blocks."""
    base = timm.create_model("deit_tiny_patch16_224", pretrained=False)
    with pytest.raises(ValueError, match="must equal num_layers"):
        apply(base, BLGMConfig(r=[4, 8, 12]), inplace=False)


@pytest.mark.parametrize(
    "r_sched",
    [
        0,
        8,
        [4, 4, 8, 8, 12, 12, 8, 8, 4, 4, 0, 0],
        [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20],
    ],
)
def test_m1_realized_r_and_token_counts_consistency(r_sched):
    """Patched model must expose realized_r and token_counts matching actual merges."""
    torch.manual_seed(0)
    cfg = BLGMConfig(r=r_sched, window=7, protect_p=0.1, guard_start_layer=0)
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        _ = model(x)

    st = model._blgm_info["state"]
    assert len(st.realized_r) == len(model.blocks)
    assert len(st.token_counts) == len(model.blocks) + 1
    assert st.token_counts == token_counts_from_r(197, st.realized_r)

    # Analytic FLOPs must agree with scripts/flops.py within 1%
    g_cost = analytic_schedule_gflops(st.token_counts, model.embed_dim)
    g_ref = analytic_vit_gflops(st.token_counts, model.embed_dim, model.blocks[0].attn.num_heads)
    rel_err = abs(g_cost - g_ref) / g_ref
    assert rel_err < 0.01, f"Analytic FLOPs mismatch: {g_cost} vs {g_ref} (rel_err={rel_err})"


def test_m2_lut_interpolation_exact_and_nonnegative():
    """LUT interpolation must be non-negative and exact on measured grid points."""
    data = {
        "t_embed_ms": 1.0,
        "t_head_ms": 0.5,
        "t_block_ms": {"20": 2.0, "40": 4.0, "80": 8.0, "197": 20.0},
        "merge_n_grid": [25, 100, 197],
        "merge_r_grid": [2, 8, 16],
        "t_merge_refresh_ms": [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
        ],
        "t_merge_reuse_ms": [
            [0.05, 0.1, 0.15],
            [0.2, 0.25, 0.3],
            [0.35, 0.4, 0.45],
        ],
    }
    lut = LatencyLUT(data)

    # Exact grid points
    assert lut.t_block(40) == pytest.approx(4.0)
    assert lut.t_block(197) == pytest.approx(20.0)
    assert lut.t_merge(100, 8, is_reuse=False) == pytest.approx(0.5)
    assert lut.t_merge(197, 16, is_reuse=True) == pytest.approx(0.45)
    assert lut.t_merge(197, 0, is_reuse=False) == 0.0

    # Interpolated values non-negative and bounded
    for n in [10, 30, 60, 150, 210]:
        assert lut.t_block(n) >= 0.0
    assert lut.t_block(30) == pytest.approx(3.0)
    assert lut.t_merge(100, 5, is_reuse=False) == pytest.approx(0.45)
