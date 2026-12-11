"""Evaluate top-1 accuracy on ImageNet validation subsets (.pt cache or ImageFolder)."""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import timm
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
TOME_ROOT = ROOT / "third_party" / "ToMe"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOME_ROOT) not in sys.path:
    sys.path.insert(0, str(TOME_ROOT))

import tome
from blgm import BLGMConfig, apply


def load_dataset(data_paths: List[str], model, max_images: Optional[int] = None) -> TensorDataset:
    """Load pre-normalized .pt cache files (e.g. p5_cal_cache.pt, p5_dev_cache.pt) or ImageFolder."""
    images_list = []
    labels_list = []
    for p_str in data_paths:
        p = Path(p_str)
        if p.suffix == ".pt":
            blob = torch.load(p, map_location="cpu", weights_only=False)
            images_list.append(blob["images"])
            labels_list.append(blob["labels"])
        else:
            from torchvision import datasets
            data_cfg = timm.data.resolve_model_data_config(model)
            transform = timm.data.create_transform(**data_cfg, is_training=False)
            ds = datasets.ImageFolder(str(p), transform=transform)
            loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
            for x, y in loader:
                images_list.append(x)
                labels_list.append(y)
                if max_images and sum(t.shape[0] for t in images_list) >= max_images:
                    break

    images = torch.cat(images_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    if max_images is not None:
        images = images[:max_images]
        labels = labels[:max_images]
    return TensorDataset(images, labels)


def evaluate_top1(
    model: torch.nn.Module,
    dataset: TensorDataset,
    batch_size: int = 32,
    device: str = "cpu",
) -> Tuple[float, int, int]:
    """Return (top1_accuracy_pct, fallback_count, final_token_count)."""
    model.eval().to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    correct = 0
    total = 0
    fallback_total = 0
    final_tokens = 197

    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += int(y.shape[0])
            if hasattr(model, "_blgm_info") and model._blgm_info.get("state") is not None:
                st = model._blgm_info["state"]
                fallback_total += st.fallback_count
                final_tokens = st.token_counts[-1]

    return 100.0 * correct / max(total, 1), fallback_total, final_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BLGM / ToMe on ImageNet val subset.")
    parser.add_argument("--model", default="deit_tiny_patch16_224")
    parser.add_argument(
        "--data",
        nargs="+",
        default=["data/p5_cal_cache.pt", "data/p5_dev_cache.pt"],
        help="One or more .pt caches or ImageFolder paths.",
    )
    parser.add_argument("--max-images", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--method", choices=["baseline", "tome", "blgm"], default="blgm")
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--reuse-k", type=int, default=1)
    parser.add_argument("--reuse-mode", choices=["cached", "rescore"], default="cached")
    parser.add_argument("--protect-p", type=float, default=0.0)
    parser.add_argument("--guard-start", type=int, default=0)
    parser.add_argument("--fallback", choices=["global", "skip"], default="global")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    base = timm.create_model(args.model, pretrained=True).eval()
    ds = load_dataset(args.data, base, max_images=args.max_images)

    if args.method == "tome":
        tome.patch.timm(base, prop_attn=True)
        base.r = args.r
        model = base
    elif args.method == "blgm":
        cfg = BLGMConfig(
            r=args.r,
            window=args.window,
            reuse_k=args.reuse_k,
            reuse_mode=args.reuse_mode,
            protect_p=args.protect_p,
            guard_start_layer=args.guard_start,
            fallback=args.fallback,
        )
        model = apply(base, cfg, inplace=True)
    else:
        model = base

    acc, fb, n_final = evaluate_top1(model, ds, batch_size=args.batch_size, device=args.device)
    print(
        f"model={args.model} method={args.method} n={len(ds)} r={args.r} "
        f"top1={acc:.2f}% final_tokens={n_final} fallbacks={fb}"
    )


if __name__ == "__main__":
    main()
