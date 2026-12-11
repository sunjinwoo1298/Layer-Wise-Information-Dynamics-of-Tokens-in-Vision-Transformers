"""Tests for M4: CLS importance, protection guard, and edge cases."""

import logging
import math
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
from blgm.importance import compute_cls_importance, compute_protection_masks
from blgm.merge import (
    blgm_merge_step,
    compute_local_scores_grouped,
    compute_local_scores_reference,
    get_ab_positions,
    select_from_best,
)
from blgm.state import init_state


def test_m4_cls_importance_matches_explicit_attention():
    """O(N*d) compute_cls_importance must match full attention CLS row."""
    torch.manual_seed(0)
    bsz, heads, n_tok, d_head = 2, 3, 197, 64
    q = torch.randn(bsz, heads, n_tok, d_head)
    k = torch.randn(bsz, heads, n_tok, d_head)
    size = torch.randint(1, 5, (bsz, n_tok, 1)).float()
    scale = 1.0 / math.sqrt(d_head)

    logits_full = (q * scale) @ k.transpose(-2, -1) + size.log()[:, None, None, :, 0]
    attn_full = logits_full.softmax(dim=-1).mean(dim=1)[:, 0, 1:]

    a_cls = compute_cls_importance(q[:, :, :1, :], k, scale, size)
    assert torch.allclose(a_cls, attn_full, atol=1e-6)


def test_m4_synthetic_guard_never_merges_protected_tokens():
    """Protected tokens (top-P by synthetic a_cls) must never be merged as src or dst."""
    torch.manual_seed(3)
    bsz, n_tok, ch = 2, 197, 64
    cfg = BLGMConfig(r=20, window=7, protect_p=0.1, guard_start_layer=0, fallback="global")
    state = init_state(bsz, n_tok, cfg.window, torch.device("cpu"), torch.float32, [20] * 12)
    x = torch.randn(bsz, n_tok, ch)
    metric = torch.randn(bsz, n_tok, ch)

    # Synthetic a_cls: make patch indices [0, 5, 10, ..., 95] (20 tokens) have huge score
    p_count = math.ceil(cfg.protect_p * (n_tok - 1))  # 20
    a_cls = torch.zeros(bsz, n_tok - 1)
    prot_patch_indices = [i * 5 for i in range(p_count)]
    a_cls[:, prot_patch_indices] = 100.0
    protected_tids = set(i + 1 for i in prot_patch_indices)

    out = blgm_merge_step(x, metric, state, cfg, r_layer=20, a_cls=a_cls, has_cls=True)
    assert out.shape[1] == n_tok - 20

    # Every protected tid must still be present with size == 1.0 (neither merged away nor absorbed src)
    for b in range(bsz):
        tids_b = state.tid[b].tolist()
        sizes_b = state.size[b, :, 0].tolist()
        tid_to_size = dict(zip(tids_b, sizes_b))
        for ptid in protected_tids:
            assert ptid in tid_to_size, f"Protected tid {ptid} was merged away as source!"
            assert tid_to_size[ptid] == 1.0, f"Protected tid {ptid} acted as destination!"


def test_m4_ref_vs_grouped_with_guard():
    """Reference and grouped similarity paths match with protection masks active."""
    torch.manual_seed(9)
    bsz, n_tok, ch = 3, 197, 64
    state = init_state(bsz, n_tok, 4, torch.device("cpu"), torch.float32, [12] * 12)
    a_pos, b_pos = get_ab_positions(state.role)
    metric = F.normalize(torch.randn(bsz, n_tok, ch), dim=-1)
    a_feat = metric.gather(1, a_pos.unsqueeze(-1).expand(-1, -1, ch))
    b_feat = metric.gather(1, b_pos.unsqueeze(-1).expand(-1, -1, ch))
    a_block = state.block_id.gather(1, a_pos)
    b_block = state.block_id.gather(1, b_pos)

    a_cls = torch.rand(bsz, n_tok - 1)
    _, a_prot, b_prot, _ = compute_protection_masks(a_cls, a_pos, b_pos, protect_p=0.2)

    ref_s, ref_d, _ = compute_local_scores_reference(
        a_feat, b_feat, a_block, b_block, a_prot=a_prot, b_prot=b_prot
    )
    grp_s, grp_d = compute_local_scores_grouped(
        a_feat, b_feat, a_block, b_block, a_prot=a_prot, b_prot=b_prot
    )
    ref_u, ref_src, ref_dst = select_from_best(ref_s, ref_d, r=12)
    grp_u, grp_src, grp_dst = select_from_best(grp_s, grp_d, r=12)
    assert torch.equal(ref_src, grp_src)
    assert torch.equal(ref_dst, grp_dst)
    assert torch.equal(ref_u, grp_u)


def test_m4_large_protect_p_shrinks_r_eff_and_logs_warning(caplog):
    """Large protect_p must shrink r_eff and log a warning without crashing."""
    torch.manual_seed(1)
    cfg = BLGMConfig(r=20, window=7, protect_p=0.45, guard_start_layer=0)
    model = apply(
        timm.create_model("deit_tiny_patch16_224", pretrained=False),
        cfg,
        inplace=True,
    ).eval()

    x = torch.randn(2, 3, 224, 224)
    with caplog.at_level(logging.WARNING, logger="blgm"):
        with torch.no_grad():
            y = model(x)

    assert not torch.isnan(y).any()
    assert any("reduced r_eff" in rec.message for rec in caplog.records)
