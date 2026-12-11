"""Analytic FLOPs and latency LUT cost models for BLGM schedules."""

from typing import List, Optional


def analytic_block_flops(
    n_tokens: int,
    embed_dim: int,
    mlp_ratio: float = 4.0,
) -> float:
    """Analytic FLOPs (2 * MACs) for one ViT block at token count N.

    Spec §4.1: FLOPs(N) = 2 * N * (4 * D^2 + 2 * m * D^2) + 4 * N^2 * D
    """
    return float(
        2 * n_tokens * (4 * embed_dim * embed_dim + 2 * mlp_ratio * embed_dim * embed_dim)
        + 4 * n_tokens * n_tokens * embed_dim
    )


def analytic_schedule_gflops(
    token_counts: List[int],
    embed_dim: int,
    mlp_ratio: float = 4.0,
    patch_size: int = 16,
    num_classes: int = 1000,
    macs_convention: bool = True,
) -> float:
    """Compute end-to-end analytic GFLOPs from per-layer token counts N_0..N_L.

    Args:
        token_counts: [N_0, N_1, ..., N_L] where N_l is input tokens to block l.
        embed_dim: Transformer embedding dimension D.
        mlp_ratio: MLP expansion ratio m.
        patch_size: Patch side length.
        num_classes: Classification head output size.
        macs_convention: If True (default, matches fvcore & scripts/flops.py),
            return G-MACs (FLOPs / 2e9). If False, return 2*MACs (FLOPs / 1e9).
    """
    n_patch0 = token_counts[0] - 1
    embed_flops = 2.0 * 3 * patch_size * patch_size * embed_dim * n_patch0
    blocks_flops = sum(
        analytic_block_flops(n_tok, embed_dim, mlp_ratio)
        for n_tok in token_counts[:-1]
    )
    head_flops = 2.0 * embed_dim * num_classes
    total_flops = embed_flops + blocks_flops + head_flops
    divisor = 2e9 if macs_convention else 1e9
    return total_flops / divisor


def token_counts_from_r(n_initial: int, realized_r: List[int]) -> List[int]:
    """Compute [N_0, N_1, ..., N_L] from initial token count and realized_r."""
    counts = [n_initial]
    cur = n_initial
    for r_l in realized_r:
        cur = max(cur - r_l, 1)
        counts.append(cur)
    return counts
