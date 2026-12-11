"""CLS-attention importance computation (O(N * d), never materializes N x N matrix)."""

import math
from typing import Optional, Tuple

import torch


def compute_cls_importance(
    q_cls: torch.Tensor,
    k: torch.Tensor,
    scale: float,
    size: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute head-averaged CLS attention over patch tokens.

    Args:
        q_cls: (B, H, 1, D_head) query for CLS token.
        k: (B, H, N, D_head) keys for all tokens (CLS at index 0).
        scale: 1 / sqrt(D_head).
        size: Optional (B, N, 1) token size tensor for proportional attention.

    Returns:
        a_cls: (B, N - 1) head-averaged CLS attention weights over patch tokens.
    """
    logits = (q_cls * scale) @ k.transpose(-2, -1)
    if size is not None:
        logits = logits + size.log()[:, None, None, :, 0]
    attn_cls = logits.softmax(dim=-1)
    return attn_cls.mean(dim=1)[:, 0, 1:]


def compute_protection_masks(
    a_cls: torch.Tensor,
    a_pos: torch.Tensor,
    b_pos: torch.Tensor,
    protect_p: float,
    has_cls: bool = True,
    random_protect: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build per-sample top-P protection masks from CLS importance scores.

    Args:
        a_cls: (B, N_patch) importance scores over patch tokens.
        a_pos: (B, Na) sequence indices of A tokens.
        b_pos: (B, Nb) sequence indices of B tokens.
        protect_p: fraction of patch tokens to protect.
        has_cls: whether index 0 in sequence is CLS.
        random_protect: if True, protect P random patch tokens (Control C2).

    Returns:
        prot_patch: (B, N_patch) bool mask over patch tokens.
        a_prot: (B, Na) bool mask over A tokens.
        b_prot: (B, Nb) bool mask over B tokens.
        p_count: integer P = ceil(protect_p * N_patch).
    """
    bsz, n_patch = a_cls.shape
    p_count = min(math.ceil(protect_p * n_patch), n_patch)
    if p_count <= 0:
        prot_patch = torch.zeros(bsz, n_patch, device=a_cls.device, dtype=torch.bool)
        a_prot = torch.zeros_like(a_pos, dtype=torch.bool)
        b_prot = torch.zeros_like(b_pos, dtype=torch.bool)
        return prot_patch, a_prot, b_prot, 0

    scores = torch.rand_like(a_cls) if random_protect else a_cls
    top_idx = scores.topk(p_count, dim=-1).indices
    prot_patch = torch.zeros(bsz, n_patch, device=a_cls.device, dtype=torch.bool)
    prot_patch.scatter_(1, top_idx, True)

    offset = 1 if has_cls else 0
    a_prot = prot_patch.gather(1, a_pos - offset)
    b_prot = prot_patch.gather(1, b_pos - offset)
    return prot_patch, a_prot, b_prot, p_count
