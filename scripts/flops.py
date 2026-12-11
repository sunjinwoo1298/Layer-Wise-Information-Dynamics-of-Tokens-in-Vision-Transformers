"""FLOPs computation: fvcore (if installed) / PyTorch FlopCounterMode + analytic cross-check."""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blgm import BLGMConfig, apply


def analytic_vit_gflops(
    token_counts: List[int],
    embed_dim: int,
    num_heads: int,
    mlp_ratio: float = 4.0,
    patch_size: int = 16,
    img_size: int = 224,
    num_classes: int = 1000,
) -> float:
    """Compute exact analytic GFLOPs (MACs*2 or MACs as standard 1e9) from per-layer token counts.

    Uses standard ViT MACs (1 MAC = 1 FLOP in fvcore convention; 2*MACs noted separately).
    """
    n0 = token_counts[0]
    n_patch0 = n0 - 1
    # Patch embed: (3 * P * P * embed_dim) * n_patch0
    macs = 3 * patch_size * patch_size * embed_dim * n_patch0
    mlp_dim = int(embed_dim * mlp_ratio)

    for n_tok in token_counts[:-1]:
        # QKV + Proj: 4 * N * D^2
        macs += 4 * n_tok * embed_dim * embed_dim
        # Attention Q@K^T and Attn@V: 2 * N^2 * D
        macs += 2 * n_tok * n_tok * embed_dim
        # MLP fc1 + fc2: 2 * N * D * mlp_dim
        macs += 2 * n_tok * embed_dim * mlp_dim

    # Classification head
    macs += embed_dim * num_classes
    return macs / 1e9


def analytic_matching_mflops(
    token_counts: List[int],
    cfg: BLGMConfig,
    head_dim: int,
    num_heads: int,
    r_sched: List[int],
) -> float:
    """Estimate auxiliary matching + importance MACs in MFLOPs."""
    macs = 0
    for layer_idx, r_l in enumerate(r_sched):
        if r_l <= 0:
            continue
        n_tok = token_counts[layer_idx]
        n_patch = max(n_tok - 1, 0)
        na = n_patch // 2
        nb = n_patch - na
        is_refresh = (cfg.reuse_k <= 1) or (layer_idx % cfg.reuse_k == 0)
        if is_refresh:
            # Local grouped matmul cost ~ Na * min(Nb, w^2/2) * head_dim
            eff_nb = min(nb, max(1, (cfg.window * cfg.window) // 2))
            macs += na * eff_nb * head_dim
        elif cfg.reuse_mode == "rescore":
            macs += na * head_dim
        if cfg.protect_p > 0.0 and layer_idx >= cfg.guard_start_layer:
            # CLS row attention: H * N * head_dim
            macs += num_heads * n_tok * head_dim
    return macs / 1e6


def measure_gflops(model: torch.nn.Module, cfg: BLGMConfig) -> Dict[str, float]:
    """Measure model GFLOPs using fvcore (if available) or torch FlopCounterMode + analytic."""
    x = torch.randn(1, 3, 224, 224)
    model.eval()
    with torch.no_grad():
        _ = model(x)
    token_counts = model._blgm_info["state"].token_counts
    r_sched = model._blgm_info["r_schedule"]

    embed_dim = model.embed_dim
    num_heads = model.blocks[0].attn.num_heads
    head_dim = embed_dim // num_heads

    analytic_g = analytic_vit_gflops(token_counts, embed_dim, num_heads)
    matching_m = analytic_matching_mflops(token_counts, cfg, head_dim, num_heads, r_sched)

    measured_g = None
    try:
        from fvcore.nn import FlopCountAnalysis
        fca = FlopCountAnalysis(model, x)
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        measured_g = fca.total() / 1e9
    except ImportError:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                _ = model(x)
        # FlopCounterMode counts 2*MACs; divide by 2 for MACs parity with fvcore/analytic
        measured_g = fc.get_total_flops() / 2e9

    return {
        "measured_gflops": measured_g,
        "analytic_gflops": analytic_g,
        "matching_mflops": matching_m,
        "final_tokens": token_counts[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute GFLOPs for BLGM.")
    parser.add_argument("--model", default="deit_tiny_patch16_224")
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--reuse-k", type=int, default=1)
    parser.add_argument("--reuse-mode", choices=["cached", "rescore"], default="cached")
    parser.add_argument("--protect-p", type=float, default=0.0)
    args = parser.parse_args()

    cfg = BLGMConfig(
        r=args.r,
        window=args.window,
        reuse_k=args.reuse_k,
        reuse_mode=args.reuse_mode,
        protect_p=args.protect_p,
    )
    model = apply(timm.create_model(args.model, pretrained=False), cfg, inplace=True)
    res = measure_gflops(model, cfg)
    print(
        f"model={args.model} r={args.r} window={args.window} "
        f"measured_GFLOPs={res['measured_gflops']:.4f} "
        f"analytic_GFLOPs={res['analytic_gflops']:.4f} "
        f"matching_MFLOPs={res['matching_mflops']:.4f} "
        f"final_tokens={res['final_tokens']}"
    )


if __name__ == "__main__":
    main()
