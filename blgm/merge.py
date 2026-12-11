"""Matching and merging primitives for BLGM."""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from blgm.config import BLGMConfig
from blgm.importance import compute_protection_masks
from blgm.state import BLGMState, ROLE_A, ROLE_B, assign_alternating_roles_
from blgm.utils import logger


def get_ab_positions(role: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return sequence positions (B, Na) of A tokens and (B, Nb) of B tokens."""
    bsz = role.shape[0]
    a_pos = (role == ROLE_A).nonzero(as_tuple=False)[:, 1].view(bsz, -1)
    b_pos = (role == ROLE_B).nonzero(as_tuple=False)[:, 1].view(bsz, -1)
    return a_pos, b_pos


def merge_wavg_and_state(
    x: torch.Tensor,
    state: BLGMState,
    a_pos: torch.Tensor,
    b_pos: torch.Tensor,
    unm_idx: torch.Tensor,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    has_cls: bool = True,
) -> torch.Tensor:
    """Size-weighted scatter-reduce merge and consistent state update.

    Output token order is [CLS (if has_cls), unmerged A (sorted), B].
    """
    _, _, ch = x.shape
    r = src_idx.shape[1]

    a_x = x.gather(1, a_pos.unsqueeze(-1).expand(-1, -1, ch))
    b_x = x.gather(1, b_pos.unsqueeze(-1).expand(-1, -1, ch))
    a_size = state.size.gather(1, a_pos.unsqueeze(-1))
    b_size = state.size.gather(1, b_pos.unsqueeze(-1))

    unm_x = a_x.gather(1, unm_idx.unsqueeze(-1).expand(-1, -1, ch))
    unm_size = a_size.gather(1, unm_idx.unsqueeze(-1))

    if r > 0:
        src_x = a_x.gather(1, src_idx.unsqueeze(-1).expand(-1, -1, ch))
        src_size = a_size.gather(1, src_idx.unsqueeze(-1))

        weighted_b = b_x * b_size
        weighted_src = src_x * src_size
        dst_sum_x = weighted_b.scatter_reduce(
            1, dst_idx.unsqueeze(-1).expand(-1, -1, ch), weighted_src, reduce="sum"
        )
        dst_size = b_size.scatter_reduce(
            1, dst_idx.unsqueeze(-1), src_size, reduce="sum"
        )
        dst_x = dst_sum_x / dst_size
    else:
        dst_x = b_x
        dst_size = b_size

    unm_pos = a_pos.gather(1, unm_idx)
    unm_block = state.block_id.gather(1, unm_pos)
    unm_tid = state.tid.gather(1, unm_pos)
    unm_role = state.role.gather(1, unm_pos)

    b_block = state.block_id.gather(1, b_pos)
    b_tid = state.tid.gather(1, b_pos)
    b_role = state.role.gather(1, b_pos)

    if has_cls:
        out_x = torch.cat([x[:, :1, :], unm_x, dst_x], dim=1)
        state.size = torch.cat([state.size[:, :1, :], unm_size, dst_size], dim=1)
        state.block_id = torch.cat([state.block_id[:, :1], unm_block, b_block], dim=1)
        state.tid = torch.cat([state.tid[:, :1], unm_tid, b_tid], dim=1)
        state.role = torch.cat([state.role[:, :1], unm_role, b_role], dim=1)
    else:
        out_x = torch.cat([unm_x, dst_x], dim=1)
        state.size = torch.cat([unm_size, dst_size], dim=1)
        state.block_id = torch.cat([unm_block, b_block], dim=1)
        state.tid = torch.cat([unm_tid, b_tid], dim=1)
        state.role = torch.cat([unm_role, b_role], dim=1)

    return out_x


def compute_local_scores_reference(
    a_feat: torch.Tensor,
    b_feat: torch.Tensor,
    a_block: torch.Tensor,
    b_block: torch.Tensor,
    a_prot: Optional[torch.Tensor] = None,
    b_prot: Optional[torch.Tensor] = None,
    random_pair: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Masked dense reference similarity computation.

    Returns:
        best_score: (B, Na)
        best_dst: (B, Na)
        scores: (B, Na, Nb) masked local similarity matrix
    """
    scores = a_feat @ b_feat.transpose(-1, -2)
    if random_pair:
        scores = torch.rand_like(scores)
    local_mask = a_block[:, :, None] == b_block[:, None, :]
    if a_prot is not None:
        local_mask = local_mask & (~a_prot[:, :, None])
    if b_prot is not None:
        local_mask = local_mask & (~b_prot[:, None, :])
    scores = scores.masked_fill(~local_mask, -math.inf)
    best_score, best_dst = scores.max(dim=-1)
    return best_score, best_dst, scores


def compute_local_scores_grouped(
    a_feat: torch.Tensor,
    b_feat: torch.Tensor,
    a_block: torch.Tensor,
    b_block: torch.Tensor,
    a_prot: Optional[torch.Tensor] = None,
    b_prot: Optional[torch.Tensor] = None,
    random_pair: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast block-grouped batched-matmul similarity computation.

    Produces identical (best_score, best_dst) to compute_local_scores_reference.
    """
    bsz, na, ch = a_feat.shape
    nb = b_feat.shape[1]
    device = a_feat.device

    n_blocks = int(max(a_block.max().item(), b_block.max().item())) + 1

    a_sort_idx = a_block.argsort(dim=-1, stable=True)
    b_sort_idx = b_block.argsort(dim=-1, stable=True)
    a_block_sorted = a_block.gather(1, a_sort_idx)
    b_block_sorted = b_block.gather(1, b_sort_idx)

    a_counts = torch.zeros(bsz, n_blocks, device=device, dtype=torch.long)
    a_counts.scatter_add_(1, a_block, torch.ones_like(a_block))
    b_counts = torch.zeros(bsz, n_blocks, device=device, dtype=torch.long)
    b_counts.scatter_add_(1, b_block, torch.ones_like(b_block))

    max_a = int(a_counts.max().item())
    max_b = int(b_counts.max().item())

    a_offsets = a_counts.cumsum(dim=-1) - a_counts
    b_offsets = b_counts.cumsum(dim=-1) - b_counts
    a_within = torch.arange(na, device=device).unsqueeze(0) - a_offsets.gather(1, a_block_sorted)
    b_within = torch.arange(nb, device=device).unsqueeze(0) - b_offsets.gather(1, b_block_sorted)

    a_grp = torch.zeros(bsz, n_blocks, max_a, ch, device=device, dtype=a_feat.dtype)
    b_grp = torch.zeros(bsz, n_blocks, max_b, ch, device=device, dtype=b_feat.dtype)
    a_valid = torch.zeros(bsz, n_blocks, max_a, device=device, dtype=torch.bool)
    b_valid = torch.zeros(bsz, n_blocks, max_b, device=device, dtype=torch.bool)
    b_orig_idx_grp = torch.zeros(bsz, n_blocks, max_b, device=device, dtype=torch.long)

    b_row_a = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, na)
    b_row_b = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, nb)

    a_feat_sorted = a_feat.gather(1, a_sort_idx.unsqueeze(-1).expand(-1, -1, ch))
    b_feat_sorted = b_feat.gather(1, b_sort_idx.unsqueeze(-1).expand(-1, -1, ch))
    a_prot_sorted = a_prot.gather(1, a_sort_idx) if a_prot is not None else None
    b_prot_sorted = b_prot.gather(1, b_sort_idx) if b_prot is not None else None

    a_grp[b_row_a, a_block_sorted, a_within] = a_feat_sorted
    b_grp[b_row_b, b_block_sorted, b_within] = b_feat_sorted
    a_valid[b_row_a, a_block_sorted, a_within] = (
        ~a_prot_sorted if a_prot_sorted is not None else True
    )
    b_valid[b_row_b, b_block_sorted, b_within] = (
        ~b_prot_sorted if b_prot_sorted is not None else True
    )
    b_orig_idx_grp[b_row_b, b_block_sorted, b_within] = b_sort_idx

    grp_scores = torch.bmm(
        a_grp.view(bsz * n_blocks, max_a, ch),
        b_grp.view(bsz * n_blocks, max_b, ch).transpose(-1, -2),
    ).view(bsz, n_blocks, max_a, max_b)

    if random_pair:
        grp_scores = torch.rand_like(grp_scores)

    grp_scores = grp_scores.masked_fill(~b_valid.unsqueeze(2), -math.inf)
    grp_scores = grp_scores.masked_fill(~a_valid.unsqueeze(3), -math.inf)

    grp_best_score, grp_best_local_dst = grp_scores.max(dim=-1)
    grp_best_dst = b_orig_idx_grp.gather(-1, grp_best_local_dst)

    best_score_sorted = grp_best_score[b_row_a, a_block_sorted, a_within]
    best_dst_sorted = grp_best_dst[b_row_a, a_block_sorted, a_within]

    best_score = torch.empty(bsz, na, device=device, dtype=a_feat.dtype)
    best_dst = torch.empty(bsz, na, device=device, dtype=torch.long)
    best_score.scatter_(1, a_sort_idx, best_score_sorted)
    best_dst.scatter_(1, a_sort_idx, best_dst_sorted)
    return best_score, best_dst


def apply_fallback(
    best_score: torch.Tensor,
    best_dst: torch.Tensor,
    a_feat: torch.Tensor,
    b_feat: torch.Tensor,
    a_prot: Optional[torch.Tensor],
    b_prot: Optional[torch.Tensor],
    fallback: str,
    random_pair: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Handle unprotected A tokens that have no finite local B match."""
    unprot_a = ~a_prot if a_prot is not None else torch.ones_like(best_score, dtype=torch.bool)
    fallback_mask = (~torch.isfinite(best_score)) & unprot_a
    n_fallbacks = int(fallback_mask.sum().item())

    if n_fallbacks == 0 or fallback == "skip":
        return best_score, best_dst, n_fallbacks

    # fallback == "global": best global unprotected B score minus 2.0
    global_scores = a_feat @ b_feat.transpose(-1, -2)
    if random_pair:
        global_scores = torch.rand_like(global_scores)
    if b_prot is not None:
        global_scores = global_scores.masked_fill(b_prot[:, None, :], -math.inf)
    if a_prot is not None:
        global_scores = global_scores.masked_fill(a_prot[:, :, None], -math.inf)

    fb_score, fb_dst = global_scores.max(dim=-1)
    fb_score = fb_score - 2.0
    best_score = torch.where(fallback_mask, fb_score, best_score)
    best_dst = torch.where(fallback_mask, fb_dst, best_dst)
    return best_score, best_dst, n_fallbacks


def select_from_best(
    best_score: torch.Tensor,
    best_dst: torch.Tensor,
    r: int,
    one_to_one: bool = False,
    scores_matrix: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select top-r A->B merges from per-A (best_score, best_dst)."""
    bsz, na = best_score.shape
    finite_counts = torch.isfinite(best_score).sum(dim=-1)
    min_finite = int(finite_counts.min().item())
    r_eff = min(r, min_finite)
    if r_eff < r:
        logger.warning(
            "Reduced r from %d to %d due to finite candidate constraint.", r, r_eff
        )

    if r_eff <= 0:
        all_a = torch.arange(na, device=best_score.device, dtype=torch.long).unsqueeze(0).expand(bsz, na)
        empty = torch.empty(bsz, 0, device=best_score.device, dtype=torch.long)
        return all_a, empty, empty

    if not one_to_one:
        edge_idx = best_score.argsort(dim=-1, descending=True)
        src_idx = edge_idx[:, :r_eff]
        unm_idx = edge_idx[:, r_eff:].sort(dim=-1)[0]
        dst_idx = best_dst.gather(1, src_idx)
        return unm_idx, src_idx, dst_idx

    # Greedy one-to-one collision resolution (ablation only)
    assert scores_matrix is not None, "one_to_one=True requires full scores_matrix"
    src_list = []
    dst_list = []
    unm_list = []
    for b in range(bsz):
        order = best_score[b].argsort(dim=-1, descending=True).tolist()
        used_dst = set()
        chosen_src = []
        chosen_dst = []
        unm = []
        for a_i in order:
            if len(chosen_src) >= r_eff:
                unm.append(a_i)
                continue
            row = scores_matrix[b, a_i]
            cand_order = row.argsort(dim=-1, descending=True).tolist()
            matched_dst = None
            for d_i in cand_order:
                if not torch.isfinite(row[d_i]):
                    break
                if d_i not in used_dst:
                    matched_dst = d_i
                    break
            if matched_dst is not None:
                used_dst.add(matched_dst)
                chosen_src.append(a_i)
                chosen_dst.append(matched_dst)
            else:
                unm.append(a_i)
        unm.sort()
        src_list.append(chosen_src)
        dst_list.append(chosen_dst)
        unm_list.append(unm)

    min_chosen = min(len(s) for s in src_list)
    if min_chosen < r_eff:
        for b in range(bsz):
            extra = src_list[b][min_chosen:]
            src_list[b] = src_list[b][:min_chosen]
            dst_list[b] = dst_list[b][:min_chosen]
            unm_list[b] = sorted(unm_list[b] + extra)

    device = best_score.device
    return (
        torch.tensor(unm_list, device=device, dtype=torch.long),
        torch.tensor(src_list, device=device, dtype=torch.long),
        torch.tensor(dst_list, device=device, dtype=torch.long),
    )


def _build_cache(
    state: BLGMState,
    a_pos: torch.Tensor,
    b_pos: torch.Tensor,
    unm_idx: torch.Tensor,
    best_score: torch.Tensor,
    best_dst: torch.Tensor,
) -> dict:
    """Build ranked reuse cache from unmerged A tokens on a refresh layer."""
    a_tid = state.tid.gather(1, a_pos)
    b_tid = state.tid.gather(1, b_pos)

    unm_tid_src = a_tid.gather(1, unm_idx)
    unm_best_dst = best_dst.gather(1, unm_idx)
    unm_tid_dst = b_tid.gather(1, unm_best_dst)
    unm_scores = best_score.gather(1, unm_idx)

    order = unm_scores.argsort(dim=-1, descending=True)
    return {
        "tid_src": unm_tid_src.gather(1, order),
        "tid_dst": unm_tid_dst.gather(1, order),
        "score": unm_scores.gather(1, order),
    }


def _try_reuse_step(
    x: torch.Tensor,
    metric: torch.Tensor,
    state: BLGMState,
    cfg: BLGMConfig,
    r_layer: int,
    a_cls: Optional[torch.Tensor],
    has_cls: bool,
) -> Optional[torch.Tensor]:
    """Attempt a reuse-layer merge from state.cache. Returns None if early refresh needed."""
    cache = state.cache
    if cache is None or cache["tid_src"].shape[1] == 0:
        return None

    bsz, n_tok, _ = x.shape
    device = x.device
    a_pos, b_pos = get_ab_positions(state.role)
    na, nb = a_pos.shape[1], b_pos.shape[1]
    if na == 0 or nb == 0:
        return x

    guard_active = (
        cfg.protect_p > 0.0
        and state.layer_idx >= cfg.guard_start_layer
        and a_cls is not None
    )
    r_eff = min(r_layer, na)
    prot_patch = None
    if guard_active:
        prot_patch, _, _, p_count = compute_protection_masks(
            a_cls=a_cls,
            a_pos=a_pos,
            b_pos=b_pos,
            protect_p=cfg.protect_p,
            has_cls=has_cls,
            random_protect=cfg.random_protect,
        )
        r_eff = max(0, min(r_layer, na - p_count))
        if r_eff < r_layer:
            logger.warning(
                "Layer %d (reuse): guard reduced r_eff from %d to %d.",
                state.layer_idx,
                r_layer,
                r_eff,
            )

    if r_eff <= 0:
        return x

    # Map persistent tids to current sequence positions (0..N-1)
    n_orig = state.n_orig if state.n_orig > 0 else int(state.tid.max().item()) + 1
    tid_to_pos = torch.full((bsz, n_orig), -1, device=device, dtype=torch.long)
    tid_to_pos.scatter_(
        1, state.tid, torch.arange(n_tok, device=device).unsqueeze(0).expand(bsz, n_tok)
    )

    cur_src_pos = tid_to_pos.gather(1, cache["tid_src"])
    cur_dst_pos = tid_to_pos.gather(1, cache["tid_dst"])
    valid_mask = (cur_src_pos >= 0) & (cur_dst_pos >= 0) & torch.isfinite(cache["score"])

    if prot_patch is not None:
        offset = 1 if has_cls else 0
        safe_src_p = (cur_src_pos - offset).clamp(min=0)
        safe_dst_p = (cur_dst_pos - offset).clamp(min=0)
        src_prot = prot_patch.gather(1, safe_src_p)
        dst_prot = prot_patch.gather(1, safe_dst_p)
        valid_mask = valid_mask & (~src_prot) & (~dst_prot)

    min_valid = int(valid_mask.sum(dim=-1).min().item())
    if min_valid < r_eff:
        # Cache exhausted or too many entries protected: trigger early refresh
        return None

    if cfg.reuse_mode == "rescore":
        ch = metric.shape[-1]
        normed = F.normalize(metric, dim=-1)
        safe_src = cur_src_pos.clamp(min=0)
        safe_dst = cur_dst_pos.clamp(min=0)
        src_feat = normed.gather(1, safe_src.unsqueeze(-1).expand(-1, -1, ch))
        dst_feat = normed.gather(1, safe_dst.unsqueeze(-1).expand(-1, -1, ch))
        recomputed = (src_feat * dst_feat).sum(dim=-1)
        cand_scores = torch.where(valid_mask, recomputed, -math.inf)
    else:
        cand_scores = torch.where(valid_mask, cache["score"], -math.inf)

    order = cand_scores.argsort(dim=-1, descending=True)
    top_idx = order[:, :r_eff]
    rem_idx = order[:, r_eff:]

    chosen_src_pos = cur_src_pos.gather(1, top_idx)
    chosen_dst_pos = cur_dst_pos.gather(1, top_idx)

    # Convert sequence positions to A/B subset indices
    pos_to_a = torch.full((bsz, n_tok), -1, device=device, dtype=torch.long)
    pos_to_a.scatter_(
        1, a_pos, torch.arange(na, device=device).unsqueeze(0).expand(bsz, na)
    )
    pos_to_b = torch.full((bsz, n_tok), -1, device=device, dtype=torch.long)
    pos_to_b.scatter_(
        1, b_pos, torch.arange(nb, device=device).unsqueeze(0).expand(bsz, nb)
    )

    src_idx = pos_to_a.gather(1, chosen_src_pos)
    dst_idx = pos_to_b.gather(1, chosen_dst_pos)

    keep_a = torch.ones(bsz, na, device=device, dtype=torch.bool)
    keep_a.scatter_(1, src_idx, False)
    unm_idx = keep_a.nonzero(as_tuple=False)[:, 1].view(bsz, na - r_eff)

    # Update cache by removing merged entries
    state.cache = {
        "tid_src": cache["tid_src"].gather(1, rem_idx),
        "tid_dst": cache["tid_dst"].gather(1, rem_idx),
        "score": cache["score"].gather(1, rem_idx),
    }
    state.layers_since_refresh += 1

    return merge_wavg_and_state(
        x, state, a_pos, b_pos, unm_idx, src_idx, dst_idx, has_cls=has_cls
    )


def blgm_merge_step(
    x: torch.Tensor,
    metric: torch.Tensor,
    state: BLGMState,
    cfg: BLGMConfig,
    r_layer: int,
    a_cls: Optional[torch.Tensor] = None,
    has_cls: bool = True,
) -> torch.Tensor:
    """Execute one BLGM merging step between attention and MLP."""
    with torch.no_grad():
        is_reuse_layer = (
            cfg.reuse_k > 1
            and state.cache is not None
            and (state.layers_since_refresh % cfg.reuse_k != 0)
        )
        if is_reuse_layer:
            reuse_out = _try_reuse_step(
                x=x,
                metric=metric,
                state=state,
                cfg=cfg,
                r_layer=r_layer,
                a_cls=a_cls,
                has_cls=has_cls,
            )
            if reuse_out is not None:
                return reuse_out

        # Refresh layer (or early refresh)
        assign_alternating_roles_(state.role, has_cls=has_cls)
        a_pos, b_pos = get_ab_positions(state.role)
        na, nb = a_pos.shape[1], b_pos.shape[1]
        if na == 0 or nb == 0 or r_layer <= 0:
            return x

        guard_active = (
            cfg.protect_p > 0.0
            and state.layer_idx >= cfg.guard_start_layer
            and a_cls is not None
        )
        a_prot = None
        b_prot = None
        r_eff = min(r_layer, na)
        if guard_active:
            _, a_prot, b_prot, p_count = compute_protection_masks(
                a_cls=a_cls,
                a_pos=a_pos,
                b_pos=b_pos,
                protect_p=cfg.protect_p,
                has_cls=has_cls,
                random_protect=cfg.random_protect,
            )
            r_eff = max(0, min(r_layer, na - p_count))
            if r_eff < r_layer:
                logger.warning(
                    "Layer %d: guard reduced r_eff from %d to %d (na=%d, P=%d).",
                    state.layer_idx,
                    r_layer,
                    r_eff,
                    na,
                    p_count,
                )

        if r_eff <= 0:
            return x

        ch = metric.shape[-1]
        normed = F.normalize(metric, dim=-1)
        a_feat = normed.gather(1, a_pos.unsqueeze(-1).expand(-1, -1, ch))
        b_feat = normed.gather(1, b_pos.unsqueeze(-1).expand(-1, -1, ch))
        a_block = state.block_id.gather(1, a_pos)
        b_block = state.block_id.gather(1, b_pos)

        scores_matrix = None
        if cfg.use_grouped and not cfg.one_to_one:
            best_score, best_dst = compute_local_scores_grouped(
                a_feat,
                b_feat,
                a_block,
                b_block,
                a_prot=a_prot,
                b_prot=b_prot,
                random_pair=cfg.random_pair,
            )
        else:
            best_score, best_dst, scores_matrix = compute_local_scores_reference(
                a_feat,
                b_feat,
                a_block,
                b_block,
                a_prot=a_prot,
                b_prot=b_prot,
                random_pair=cfg.random_pair,
            )

        best_score, best_dst, n_fb = apply_fallback(
            best_score,
            best_dst,
            a_feat,
            b_feat,
            a_prot,
            b_prot,
            cfg.fallback,
            random_pair=cfg.random_pair,
        )
        state.fallback_count += n_fb

        unm_idx, src_idx, dst_idx = select_from_best(
            best_score,
            best_dst,
            r_eff,
            one_to_one=cfg.one_to_one,
            scores_matrix=scores_matrix,
        )

        if cfg.reuse_k > 1:
            state.cache = _build_cache(
                state, a_pos, b_pos, unm_idx, best_score, best_dst
            )
            state.layers_since_refresh = 1
        else:
            state.cache = None
            state.layers_since_refresh = 0

    if src_idx.shape[1] == 0:
        return x
    return merge_wavg_and_state(
        x, state, a_pos, b_pos, unm_idx, src_idx, dst_idx, has_cls=has_cls
    )
