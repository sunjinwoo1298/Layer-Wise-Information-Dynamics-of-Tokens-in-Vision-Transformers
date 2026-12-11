"""Tests for M1 no-op parity and M2 ToMe equivalence."""

import sys
from pathlib import Path

import pytest
import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
TOME_ROOT = ROOT / "third_party" / "ToMe"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOME_ROOT) not in sys.path:
    sys.path.insert(0, str(TOME_ROOT))

import tome
from blgm import BLGMConfig, apply


@pytest.mark.parametrize("model_name", ["deit_tiny_patch16_224", "deit_small_patch16_224"])
def test_m1_noop_parity_r0(model_name: str):
    """M1: Patched model with r=0 must match unpatched timm model."""
    torch.manual_seed(0)
    ref = timm.create_model(model_name, pretrained=False).eval()
    patched = apply(ref, BLGMConfig(r=0), inplace=False).eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y_ref = ref(x)
        y_patched = patched(x)

    max_diff = (y_ref - y_patched).abs().max().item()
    assert max_diff < 1e-5, f"M1 r=0 parity failed for {model_name}: max_diff={max_diff}"
    assert patched._blgm_info["state"].token_counts == [197] * (len(ref.blocks) + 1)


@pytest.mark.parametrize("r_val", [8, 12, [4, 8, 12, 8, 4, 0, 0, 0, 0, 0, 0, 0]])
def test_m2_tome_equivalence_random(r_val):
    """M2: Global BLGM (window=14, protect_p=0, reuse_k=1) must match ToMe within 1e-4."""
    torch.manual_seed(42)
    base = timm.create_model("deit_tiny_patch16_224", pretrained=False).eval()

    import copy
    m_tome = copy.deepcopy(base)
    tome.patch.timm(m_tome, prop_attn=True)
    m_tome.r = r_val

    m_blgm = apply(
        base,
        BLGMConfig(r=r_val, window=14, protect_p=0.0, reuse_k=1, prop_attn=True),
        inplace=False,
    ).eval()

    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        y_tome = m_tome(x)
        y_blgm = m_blgm(x)

    max_diff = (y_tome - y_blgm).abs().max().item()
    assert max_diff < 1e-4, f"ToMe equivalence failed for r={r_val}: max_diff={max_diff}"


def test_m2_tome_equivalence_real_images():
    """M2: Global BLGM must match ToMe within 1e-4 on 32 real ImageNet images."""
    cache_path = ROOT / "data" / "p5_cal_cache.pt"
    if not cache_path.exists():
        pytest.skip("Real image cache data/p5_cal_cache.pt not found")

    blob = torch.load(cache_path, map_location="cpu", weights_only=False)
    imgs = blob["images"][:32]

    torch.manual_seed(0)
    base = timm.create_model("deit_tiny_patch16_224", pretrained=False).eval()

    import copy
    m_tome = copy.deepcopy(base)
    tome.patch.timm(m_tome, prop_attn=True)
    m_tome.r = 8

    m_blgm = apply(
        base,
        BLGMConfig(r=8, window=14, protect_p=0.0, reuse_k=1, prop_attn=True),
        inplace=False,
    ).eval()
    for blk in m_blgm.blocks:
        blk.attn.fused_attn = False

    with torch.no_grad():
        y_tome = m_tome(imgs)
        y_blgm = m_blgm(imgs)

    max_diff = (y_tome - y_blgm).abs().max().item()
    assert max_diff < 1e-4, f"ToMe real-image equivalence failed: max_diff={max_diff}"
