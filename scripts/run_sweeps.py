"""Run the BLGM experiment sweep grid on 250+250 ImageNet val subsets (CPU-friendly)."""

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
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
from scripts.benchmark import get_env_info, run_benchmark
from scripts.eval_imagenet import evaluate_top1, load_dataset
from scripts.flops import analytic_matching_mflops, analytic_vit_gflops


def _eval_row(
    base_model: torch.nn.Module,
    model_name: str,
    config_id: str,
    method: str,
    r: int,
    cfg: BLGMConfig,
    ds_cal,
    ds_dev,
    env: Dict[str, str],
    device: str,
    bench_batch: int,
    bench_warmup: int,
    bench_iters: int,
) -> Dict[str, Any]:
    """Evaluate one (model, config, r) cell on 250 cal + 250 dev images."""
    m = copy.deepcopy(base_model).eval()
    if method == "tome":
        tome.patch.timm(m, prop_attn=True)
        m.r = r
    elif method == "blgm":
        m = apply(m, cfg, inplace=True)

    cal_top1, fb_cal, n_final = evaluate_top1(m, ds_cal, batch_size=32, device=device)
    dev_top1, fb_dev, _ = evaluate_top1(m, ds_dev, batch_size=32, device=device)
    top1 = 0.5 * (cal_top1 + dev_top1)
    fallbacks = fb_cal + fb_dev

    # Analytic GFLOPs
    embed_dim = base_model.embed_dim
    num_heads = base_model.blocks[0].attn.num_heads
    head_dim = embed_dim // num_heads
    if method == "blgm":
        token_counts = m._blgm_info["state"].token_counts
        r_sched = m._blgm_info["r_schedule"]
        matching_mflops = analytic_matching_mflops(
            token_counts, cfg, head_dim, num_heads, r_sched
        )
    else:
        n_layers = len(base_model.blocks)
        if method == "baseline" or r == 0:
            token_counts = [197] * (n_layers + 1)
            n_final = 197
        else:
            token_counts = [197]
            cur = 197
            for _ in range(n_layers):
                cur = max(cur - min(r, (cur - 1) // 2), 1)
                token_counts.append(cur)
            n_final = token_counts[-1]
        matching_mflops = 0.0

    gflops = analytic_vit_gflops(token_counts, embed_dim, num_heads)

    bench = run_benchmark(
        m,
        batch_size=bench_batch,
        warmup=bench_warmup,
        iters=bench_iters,
        device=device,
        use_fp16=False,
        profile=(method == "blgm"),
    )

    return {
        "model": model_name,
        "config_id": config_id,
        "method": method,
        "r": r,
        "window": cfg.window if method == "blgm" else (14 if method == "tome" else 0),
        "reuse_k": cfg.reuse_k if method == "blgm" else 1,
        "reuse_mode": cfg.reuse_mode if method == "blgm" else "none",
        "protect_p": cfg.protect_p if method == "blgm" else 0.0,
        "guard_start": cfg.guard_start_layer if method == "blgm" else 0,
        "one_to_one": cfg.one_to_one if method == "blgm" else False,
        "metric": cfg.metric if method == "blgm" else "k",
        "cal_top1": round(cal_top1, 2),
        "dev_top1": round(dev_top1, 2),
        "top1": round(top1, 2),
        "gflops": round(gflops, 4),
        "matching_mflops": round(matching_mflops, 4),
        "final_tokens": n_final,
        "img_per_sec": round(bench["img_per_sec"], 2),
        "latency_ms": round(bench["latency_ms"], 2),
        "peak_mem_mb": round(bench["peak_mem_mb"], 2),
        "matching_ms": round(bench["merge_ms"], 2),
        "fallback_count": fallbacks,
        "hardware": env["hardware"],
        "torch": env["torch"],
        "timm": env["timm"],
        "git_commit": env["git_commit"],
    }


def run_model_sweep(
    model_name: str,
    r_values: List[int],
    cal_path: str,
    dev_path: str,
    device: str,
    bench_batch: int,
    bench_warmup: int,
    bench_iters: int,
) -> pd.DataFrame:
    """Run the Section 9 sweep grid for a single model."""
    base_model = timm.create_model(model_name, pretrained=True).eval()
    ds_cal = load_dataset([cal_path], base_model, max_images=250)
    ds_dev = load_dataset([dev_path], base_model, max_images=250)
    env = get_env_info(device)

    rows: List[Dict[str, Any]] = []

    def add(cid: str, method: str, r: int, cfg: BLGMConfig) -> Dict[str, Any]:
        row = _eval_row(
            base_model,
            model_name,
            cid,
            method,
            r,
            cfg,
            ds_cal,
            ds_dev,
            env,
            device,
            bench_batch,
            bench_warmup,
            bench_iters,
        )
        rows.append(row)
        print(
            f"[{model_name}] {cid:24s} r={r:2d} top1={row['top1']:5.2f}% "
            f"gflops={row['gflops']:.3f} img/s={row['img_per_sec']:.2f}",
            flush=True,
        )
        return row

    # B0: no merging
    add("B0_baseline", "baseline", 0, BLGMConfig(r=0))

    # T: official ToMe
    for r in r_values:
        add("T_tome", "tome", r, BLGMConfig(r=r, window=14))

    # E1: window in {2, 4, 7}, no guard, k=1
    e1_scores: Dict[int, List[float]] = {2: [], 4: [], 7: []}
    for w in [2, 4, 7]:
        for r in r_values:
            row = add(f"E1_w{w}", "blgm", r, BLGMConfig(r=r, window=w, reuse_k=1))
            e1_scores[w].append(row["cal_top1"])

    best_w = max(e1_scores, key=lambda w: sum(e1_scores[w]) / len(e1_scores[w]))

    # E2: best E1 window + reuse k in {2, 3, 4}, both reuse modes
    e2_scores: Dict[tuple, List[float]] = {}
    for mode in ["cached", "rescore"]:
        for k in [2, 3, 4]:
            e2_scores[(k, mode)] = []
            for r in r_values:
                row = add(
                    f"E2_w{best_w}_k{k}_{mode}",
                    "blgm",
                    r,
                    BLGMConfig(r=r, window=best_w, reuse_k=k, reuse_mode=mode),
                )
                e2_scores[(k, mode)].append(row["cal_top1"])

    best_k, best_mode = max(
        e2_scores, key=lambda km: sum(e2_scores[km]) / len(e2_scores[km])
    )

    # E3: E2 best + guard p in {0.05, 0.1, 0.2}, guard_start in {0, 4}
    e3_scores: Dict[tuple, List[float]] = {}
    for gs in [0, 4]:
        for p in [0.05, 0.1, 0.2]:
            e3_scores[(p, gs)] = []
            for r in r_values:
                row = add(
                    f"E3_p{p}_gs{gs}",
                    "blgm",
                    r,
                    BLGMConfig(
                        r=r,
                        window=best_w,
                        reuse_k=best_k,
                        reuse_mode=best_mode,
                        protect_p=p,
                        guard_start_layer=gs,
                    ),
                )
                e3_scores[(p, gs)].append(row["cal_top1"])

    best_p, best_gs = max(
        e3_scores, key=lambda pg: sum(e3_scores[pg]) / len(e3_scores[pg])
    )

    # C1: random pairing within window
    for r in r_values:
        add(
            "C1_random_pair",
            "blgm",
            r,
            BLGMConfig(r=r, window=best_w, random_pair=True),
        )

    # C2: random protection (same best_p)
    for r in r_values:
        add(
            "C2_random_protect",
            "blgm",
            r,
            BLGMConfig(
                r=r,
                window=best_w,
                reuse_k=best_k,
                reuse_mode=best_mode,
                protect_p=best_p,
                guard_start_layer=best_gs,
                random_protect=True,
            ),
        )

    # A1: one_to_one=True ablation
    for r in r_values:
        add(
            "A1_one_to_one",
            "blgm",
            r,
            BLGMConfig(r=r, window=best_w, one_to_one=True),
        )

    # A2: metric="x" ablation
    for r in r_values:
        add(
            "A2_metric_x",
            "blgm",
            r,
            BLGMConfig(r=r, window=best_w, metric="x"),
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BLGM sweep grid on 250+250 images.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["deit_tiny_patch16_224", "deit_small_patch16_224"],
    )
    parser.add_argument("--r-values", nargs="+", type=int, default=[4, 8, 12, 16])
    parser.add_argument("--cal-data", default="data/p5_cal_cache.pt")
    parser.add_argument("--dev-data", default="data/p5_dev_cache.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bench-batch", type=int, default=16)
    parser.add_argument("--bench-warmup", type=int, default=1)
    parser.add_argument("--bench-iters", type=int, default=3)
    parser.add_argument("--out-dir", default="results/blgm")
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    for m_name in args.models:
        df = run_model_sweep(
            model_name=m_name,
            r_values=args.r_values,
            cal_path=args.cal_data,
            dev_path=args.dev_data,
            device=args.device,
            bench_batch=args.bench_batch,
            bench_warmup=args.bench_warmup,
            bench_iters=args.bench_iters,
        )
        df.to_csv(out_dir / f"sweeps_{m_name}.csv", index=False)
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(out_dir / "sweeps.csv", index=False)
    print(f"Saved sweep results to {out_dir / 'sweeps.csv'} ({len(combined)} rows)")


if __name__ == "__main__":
    main()
