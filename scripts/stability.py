"""Cross-layer ranking stability analysis (justifies reuse_k)."""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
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
    get_ab_positions,
)
from blgm.state import assign_alternating_roles_, init_state


def _spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    """Pure-PyTorch Spearman rank correlation for 1D tensors."""
    if x.numel() < 2:
        return float("nan")
    rx = x.argsort().argsort().float()
    ry = y.argsort().argsort().float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = rx.norm() * ry.norm()
    if denom.item() == 0.0:
        return 0.0
    return float((rx * ry).sum().item() / denom.item())


def analyze_stability(
    model_name: str = "deit_tiny_patch16_224",
    data_path: str = "data/p5_cal_cache.pt",
    n_images: int = 32,
    r: int = 8,
    window: int = 7,
    out_dir: str = "results/blgm",
) -> pd.DataFrame:
    """Measure layer l vs l+1 top-r IoU and Spearman correlation of scores."""
    blob = torch.load(ROOT / data_path, map_location="cpu", weights_only=False)
    imgs = blob["images"][:n_images]

    cfg = BLGMConfig(r=r, window=window, reuse_k=1, protect_p=0.0)
    model = timm.create_model(model_name, pretrained=True).eval()
    model = apply(model, cfg, inplace=True)

    # Hook each block to capture metric and state BEFORE merging, keeping roles fixed across layers
    # by running a manual forward through blocks so we can inspect fresh rankings at l and l+1.
    with torch.inference_mode():
        x = model.patch_embed(imgs)
        x = model._pos_embed(x)
        x = model.patch_drop(x)
        x = model.norm_pre(x)

        bsz, n_tok, _ = x.shape
        state = init_state(
            bsz, n_tok, window, x.device, x.dtype, [r] * len(model.blocks), has_cls=True
        )

        layer_rankings: List[Dict[int, dict]] = []
        for l_idx, blk in enumerate(model.blocks):
            attn_size = state.size if cfg.prop_attn else None
            x_attn, metric, _ = blk.attn(blk.norm1(x), size=attn_size, need_cls_attn=False)
            x = x + blk.drop_path1(blk.ls1(x_attn))

            # Compute fresh local scores on current surviving tokens (with alternating roles)
            assign_alternating_roles_(state.role, has_cls=True)
            a_pos, b_pos = get_ab_positions(state.role)
            na = a_pos.shape[1]
            normed = F.normalize(metric, dim=-1)
            ch = normed.shape[-1]
            a_feat = normed.gather(1, a_pos.unsqueeze(-1).expand(-1, -1, ch))
            b_feat = normed.gather(1, b_pos.unsqueeze(-1).expand(-1, -1, ch))
            a_block = state.block_id.gather(1, a_pos)
            b_block = state.block_id.gather(1, b_pos)

            best_score, best_dst = compute_local_scores_grouped(a_feat, b_feat, a_block, b_block)
            best_score, best_dst, _ = apply_fallback(
                best_score, best_dst, a_feat, b_feat, None, None, cfg.fallback
            )

            a_tid = state.tid.gather(1, a_pos)
            b_tid = state.tid.gather(1, b_pos)
            dst_tid = b_tid.gather(1, best_dst)

            per_sample = {}
            for b in range(bsz):
                order = best_score[b].argsort(descending=True)
                top_r_pairs = set(
                    (int(a_tid[b, idx].item()), int(dst_tid[b, idx].item()))
                    for idx in order[:r].tolist()
                )
                next_r_pairs = set(
                    (int(a_tid[b, idx].item()), int(dst_tid[b, idx].item()))
                    for idx in order[r : 2 * r].tolist()
                )
                pair_scores = {
                    (int(a_tid[b, i].item()), int(dst_tid[b, i].item())): float(best_score[b, i].item())
                    for i in range(na)
                    if torch.isfinite(best_score[b, i])
                }
                per_sample[b] = {
                    "top_r": top_r_pairs,
                    "next_r": next_r_pairs,
                    "scores": pair_scores,
                }
            layer_rankings.append(per_sample)

            # Perform actual merge for next layer
            state.layer_idx = l_idx
            x = blgm_merge_step(x, metric, state, cfg, r_layer=r, has_cls=True)
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))

    rows = []
    for l_idx in range(len(layer_rankings) - 1):
        ious = []
        spearmans = []
        for b in range(bsz):
            r0 = layer_rankings[l_idx][b]
            r1 = layer_rankings[l_idx + 1][b]
            inter = len(r0["next_r"] & r1["top_r"])
            union = len(r0["next_r"] | r1["top_r"])
            ious.append(inter / union if union > 0 else 0.0)

            common = [k for k in r0["scores"] if k in r1["scores"]]
            if len(common) >= 2:
                s0 = torch.tensor([r0["scores"][k] for k in common])
                s1 = torch.tensor([r1["scores"][k] for k in common])
                spearmans.append(_spearman_corr(s0, s1))

        rows.append(
            {
                "layer_from": l_idx,
                "layer_to": l_idx + 1,
                "top_r_iou": sum(ious) / len(ious),
                "spearman": sum(spearmans) / len(spearmans) if spearmans else float("nan"),
            }
        )

    df = pd.DataFrame(rows)
    out = ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "stability.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["layer_from"], df["top_r_iou"], marker="o", label="Top-r Pair IoU")
    ax.plot(df["layer_from"], df["spearman"], marker="s", label="Spearman Corr (surviving)")
    ax.set_xlabel("Layer l (compared to l+1)")
    ax.set_ylabel("Stability")
    ax.set_title(f"Cross-Layer Ranking Stability ({model_name}, r={r}, w={window})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "stability.png", dpi=150)
    plt.close(fig)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze cross-layer ranking stability.")
    parser.add_argument("--model", default="deit_tiny_patch16_224")
    parser.add_argument("--data", default="data/p5_cal_cache.pt")
    parser.add_argument("--n-images", type=int, default=32)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--out-dir", default="results/blgm")
    args = parser.parse_args()

    df = analyze_stability(
        model_name=args.model,
        data_path=args.data,
        n_images=args.n_images,
        r=args.r,
        window=args.window,
        out_dir=args.out_dir,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
