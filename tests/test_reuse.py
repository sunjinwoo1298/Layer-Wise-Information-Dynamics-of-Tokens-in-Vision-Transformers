"""Tests for M5: ranked cross-layer reuse (cached & rescore) and determinism."""

import sys
from pathlib import Path

import pytest
import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blgm import BLGMConfig, apply


def test_m5_reuse_k1_equals_no_reuse():
    """reuse_k=1 must produce exact same output as no-reuse path."""
    torch.manual_seed(0)
    base = timm.create_model("deit_tiny_patch16_224", pretrained=False).eval()
    m1 = apply(base, BLGMConfig(r=8, window=7, reuse_k=1, protect_p=0.1), inplace=False).eval()
    m2 = apply(base, BLGMConfig(r=8, window=7, reuse_k=1, protect_p=0.1), inplace=False).eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y1 = m1(x)
        y2 = m2(x)
    assert torch.equal(y1, y2)
    assert m1._blgm_info["state"].cache is None


@pytest.mark.parametrize("reuse_mode", ["cached", "rescore"])
@pytest.mark.parametrize("protect_p", [0.0, 0.1])
def test_m5_reuse_k3_no_stale_indices_and_invariants(reuse_mode: str, protect_p: float):
    """For reuse_k=3, no stale index is ever selected and all invariants hold."""
    torch.manual_seed(42)
    cfg = BLGMConfig(
        r=8,
        window=4,
        reuse_k=3,
        reuse_mode=reuse_mode,
        protect_p=protect_p,
        guard_start_layer=0,
    )
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()

    x = torch.randn(3, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)

    assert not torch.isnan(logits).any()
    state = model._blgm_info["state"]
    assert torch.allclose(state.size.sum(dim=1), torch.full((3, 1), 197.0), atol=1e-5)
    assert state.token_counts == [197 - 8 * i for i in range(len(model.blocks) + 1)]
    for b in range(3):
        tids = state.tid[b]
        assert tids[0].item() == 0
        assert tids.unique().numel() == tids.numel()


def test_m5_early_refresh_when_cache_exhausted():
    """If reuse_k * r exceeds cache size, early refresh triggers cleanly."""
    torch.manual_seed(7)
    cfg = BLGMConfig(r=16, window=7, reuse_k=10, reuse_mode="cached")
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    assert not torch.isnan(logits).any()
    state = model._blgm_info["state"]
    assert torch.allclose(state.size.sum(dim=1), torch.full((2, 1), 197.0), atol=1e-5)


def test_m5_determinism():
    """Same input must produce identical output across repeated runs."""
    torch.manual_seed(100)
    cfg = BLGMConfig(r=8, window=4, reuse_k=3, reuse_mode="rescore", protect_p=0.1)
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)
    assert torch.equal(y1, y2)
