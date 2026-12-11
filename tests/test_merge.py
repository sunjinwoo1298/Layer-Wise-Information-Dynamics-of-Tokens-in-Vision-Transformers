"""Tests for M3: reference vs grouped matching, invariants, and fallback."""

import sys
from pathlib import Path

import pytest
import timm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blgm import BLGMConfig, apply
from blgm.merge import (
    apply_fallback,
    blgm_merge_step,
    compute_local_scores_grouped,
    compute_local_scores_reference,
    get_ab_positions,
    select_from_best,
)
from blgm.state import ROLE_A, ROLE_B, init_state


@pytest.mark.parametrize("window", [2, 4, 7, 14])
def test_m3_reference_vs_grouped_equivalence(window: int):
    """Reference and grouped similarity paths must select identical (src, dst) pairs."""
    torch.manual_seed(123 + window)
    bsz, n_tok, ch = 4, 197, 64
    state = init_state(bsz, n_tok, window, torch.device("cpu"), torch.float32, [8] * 12)
    a_pos, b_pos = get_ab_positions(state.role)
    metric = F.normalize(torch.randn(bsz, n_tok, ch), dim=-1)
    a_feat = metric.gather(1, a_pos.unsqueeze(-1).expand(-1, -1, ch))
    b_feat = metric.gather(1, b_pos.unsqueeze(-1).expand(-1, -1, ch))
    a_block = state.block_id.gather(1, a_pos)
    b_block = state.block_id.gather(1, b_pos)

    ref_score, ref_dst, _ = compute_local_scores_reference(a_feat, b_feat, a_block, b_block)
    grp_score, grp_dst = compute_local_scores_grouped(a_feat, b_feat, a_block, b_block)

    ref_unm, ref_src, ref_d = select_from_best(ref_score, ref_dst, r=12)
    grp_unm, grp_src, grp_d = select_from_best(grp_score, grp_dst, r=12)

    assert torch.equal(ref_src, grp_src)
    assert torch.equal(ref_d, grp_d)
    assert torch.equal(ref_unm, grp_unm)


@pytest.mark.parametrize("batch_size", [1, 8])
@pytest.mark.parametrize("window", [2, 4, 7, 14])
@pytest.mark.parametrize("fallback", ["global", "skip"])
def test_m3_invariants_fp32(batch_size: int, window: int, fallback: str):
    """Assert Section 5 invariants across configs and batch sizes."""
    torch.manual_seed(7)
    cfg = BLGMConfig(r=8, window=window, fallback=fallback)
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()

    x = torch.randn(batch_size, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)

    assert not torch.isnan(logits).any()
    state = model._blgm_info["state"]
    # Invariant 1: size.sum == N_original
    assert torch.allclose(
        state.size.sum(dim=1),
        torch.full((batch_size, 1), 197.0),
        atol=1e-5,
    )
    # Invariant 2: uniform token count across batch
    assert state.size.shape[1] == state.token_counts[-1]
    # Invariant 5: unique tid per sample, CLS tid=0 at index 0
    for b in range(batch_size):
        tids = state.tid[b]
        assert tids[0].item() == 0
        assert tids.unique().numel() == tids.numel()


def test_m3_invariants_fp16_merge_step():
    """Assert Section 5 invariants in fp16 on blgm_merge_step."""
    torch.manual_seed(11)
    bsz, n_tok, ch = 4, 197, 192
    cfg = BLGMConfig(r=12, window=4, fallback="skip")
    state = init_state(bsz, n_tok, cfg.window, torch.device("cpu"), torch.float16, [12] * 12)
    x = torch.randn(bsz, n_tok, ch, dtype=torch.float16)
    metric = torch.randn(bsz, n_tok, 64, dtype=torch.float16)

    for _ in range(4):
        n_prev = x.shape[1]
        x = blgm_merge_step(x, metric[:, :n_prev, :], state, cfg, r_layer=12)
        assert not torch.isnan(x).any()
        assert torch.allclose(state.size.float().sum(dim=1), torch.full((bsz, 1), 197.0))
        assert x.shape[1] <= n_prev
        for b in range(bsz):
            assert state.tid[b, 0].item() == 0
            assert state.tid[b].unique().numel() == state.tid[b].numel()


def test_m3_tiny_window_fallback_and_skip():
    """Tiny window (window=1) triggers fallback without NaNs; skip keeps block_id matching."""
    torch.manual_seed(5)
    # window=1 means each patch has its own unique block_id -> 0 local B matches!
    cfg_global = BLGMConfig(r=8, window=1, fallback="global")
    m_global = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg_global,
        inplace=True,
    ).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y_g = m_global(x)
    assert not torch.isnan(y_g).any()
    assert m_global._blgm_info["state"].fallback_count > 0
    assert m_global._blgm_info["state"].size.shape[1] < 197

    cfg_skip = BLGMConfig(r=8, window=1, fallback="skip")
    m_skip = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg_skip,
        inplace=True,
    ).eval()
    with torch.no_grad():
        y_s = m_skip(x)
    assert not torch.isnan(y_s).any()
    # With window=1 and skip, no tokens can merge, so token count stays 197
    assert m_skip._blgm_info["state"].size.shape[1] == 197
