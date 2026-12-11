"""Per-forward token state tracking for BLGM."""

from dataclasses import dataclass
from typing import Optional

import math
import torch


ROLE_A = 0
ROLE_B = 1
ROLE_CLS = 2


@dataclass
class BLGMState:
    """Mutable per-forward-pass token metadata."""

    size: torch.Tensor  # (B, N, 1) float
    block_id: torch.Tensor  # (B, N) long; CLS = -1
    tid: torch.Tensor  # (B, N) long; persistent token IDs (0 = CLS)
    role: torch.Tensor  # (B, N) int8; 0=A, 1=B, 2=CLS
    cache: Optional[dict] = None
    layers_since_refresh: int = 0
    fallback_count: int = 0
    r_schedule: Optional[list[int]] = None
    layer_idx: int = 0
    n_orig: int = 0
    token_counts: Optional[list[int]] = None
    realized_r: Optional[list[int]] = None
    profile_stats: Optional[dict] = None


def compute_patch_block_ids(
    grid_side: int, window: int, device: torch.device
) -> torch.Tensor:
    """Compute (grid_side * grid_side,) block IDs for patch tokens."""
    coords = torch.arange(grid_side, device=device, dtype=torch.long)
    rows = coords[:, None].expand(grid_side, grid_side)
    cols = coords[None, :].expand(grid_side, grid_side)
    n_blocks_w = math.ceil(grid_side / window)
    block_ids = (rows // window) * n_blocks_w + (cols // window)
    return block_ids.reshape(-1)


def init_state(
    batch_size: int,
    num_tokens: int,
    window: int,
    device: torch.device,
    dtype: torch.dtype,
    r_schedule: list[int],
    has_cls: bool = True,
) -> BLGMState:
    """Initialize BLGMState at the start of a forward pass."""
    n_patch = num_tokens - 1 if has_cls else num_tokens
    grid_side = int(math.isqrt(n_patch))
    if grid_side * grid_side != n_patch:
        raise ValueError(f"Expected square patch grid, got n_patch={n_patch}")

    size = torch.ones(batch_size, num_tokens, 1, device=device, dtype=dtype)
    patch_blocks = compute_patch_block_ids(grid_side, window, device)

    if has_cls:
        cls_block = torch.full((1,), -1, device=device, dtype=torch.long)
        block_id_1d = torch.cat([cls_block, patch_blocks], dim=0)
    else:
        block_id_1d = patch_blocks

    block_id = block_id_1d.unsqueeze(0).expand(batch_size, num_tokens).clone()
    tid = (
        torch.arange(num_tokens, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch_size, num_tokens)
        .clone()
    )
    role = torch.empty(batch_size, num_tokens, device=device, dtype=torch.int8)
    assign_alternating_roles_(role, has_cls=has_cls)

    return BLGMState(
        size=size,
        block_id=block_id,
        tid=tid,
        role=role,
        cache=None,
        layers_since_refresh=0,
        fallback_count=0,
        r_schedule=list(r_schedule),
        layer_idx=0,
        n_orig=num_tokens,
        token_counts=[num_tokens],
        realized_r=[],
        profile_stats=None,
    )


def assign_alternating_roles_(role: torch.Tensor, has_cls: bool = True) -> None:
    """Assign alternating roles in-place matching ToMe's ::2 / 1::2 split.

    When has_cls=True:
      idx 0 -> ROLE_CLS (2)
      idx 1, 3, 5, ... -> ROLE_B (1)
      idx 2, 4, 6, ... -> ROLE_A (0)
    """
    if has_cls:
        role[:, 0] = ROLE_CLS
        role[:, 1::2] = ROLE_B
        role[:, 2::2] = ROLE_A
    else:
        role[:, ::2] = ROLE_A
        role[:, 1::2] = ROLE_B
