"""CLI to run latency-aware marginal greedy schedule search."""

import argparse
import json
import sys
from pathlib import Path

import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blgm import BLGMConfig, apply
from blgm.schedule.latency_lut import LatencyLUT
from blgm.schedule.local_search import run_relocation_local_search
from blgm.schedule.search import run_marginal_greedy_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Run marginal greedy schedule search.")
    parser.add_argument("--model", default="deit_tiny_patch16_224")
    parser.add_argument("--cal-data", default="data/p5_cal_cache.pt")
    parser.add_argument("--search-n", type=int, default=96)
    parser.add_argument("--lut", default="results/schedule/lut_deit_tiny_patch16_224_cpu_fp32_bs16.json")
    parser.add_argument("--step-delta", type=int, default=2)
    parser.add_argument("--objective", choices=["latency", "flops"], default="latency")
    parser.add_argument("--sensitivity", choices=["marginal", "independent"], default="marginal")
    parser.add_argument("--mode", choices=["greedy", "local", "budget", "accuracy"], default="greedy")
    parser.add_argument("--init-r", type=int, default=8, help="Constant init r for local/budget/accuracy modes.")
    parser.add_argument("--init-json", default="", help="Optional trajectory JSON whose last r initializes local search.")
    parser.add_argument("--lam", type=float, default=0.001, help="Cost weight lambda for local mode.")
    parser.add_argument("--budget", type=float, default=None, help="Target cost budget for budget mode.")
    parser.add_argument("--kl-target", type=float, default=None, help="Target KL for accuracy mode.")
    parser.add_argument("--max-rounds", type=int, default=40)
    parser.add_argument("--lazy", type=int, default=0)
    parser.add_argument("--min-tokens", type=int, default=17)
    parser.add_argument("--kl-max", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--reuse-k", type=int, default=2)
    parser.add_argument("--reuse-mode", choices=["cached", "rescore"], default="rescore")
    parser.add_argument("--protect-p", type=float, default=0.1)
    parser.add_argument("--guard-start", type=int, default=0)
    parser.add_argument("--merge-start", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default="results/schedule/trajectory_deit_tiny.json")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    blob = torch.load(ROOT / args.cal_data, map_location="cpu", weights_only=False)
    search_imgs = blob["images"][: args.search_n]

    cfg = BLGMConfig(
        r=0,
        window=args.window,
        reuse_k=args.reuse_k,
        reuse_mode=args.reuse_mode,
        protect_p=args.protect_p,
        guard_start_layer=args.guard_start,
        merge_start_layer=args.merge_start,
    )
    model = apply(timm.create_model(args.model, pretrained=True), cfg, inplace=True).eval()
    lut = LatencyLUT.load(ROOT / args.lut) if args.lut else None

    if args.mode == "greedy":
        result = run_marginal_greedy_search(
            model=model,
            cfg=cfg,
            images=search_imgs,
            lut=lut,
            step_delta=args.step_delta,
            objective=args.objective,
            sensitivity=args.sensitivity,
            lazy_m=args.lazy,
            min_tokens=args.min_tokens,
            kl_max=args.kl_max,
            max_steps=args.max_steps,
            verbose=True,
        )
    else:
        n_layers = len(model.blocks)
        if args.init_json:
            with open(ROOT / args.init_json, "r", encoding="utf-8") as f:
                init_r = list(json.load(f)["trajectory"][-1]["r"])
        else:
            init_r = [args.init_r] * (n_layers - 1) + [0]
        result = run_relocation_local_search(
            model=model,
            cfg=cfg,
            images=search_imgs,
            init_r=init_r,
            lut=lut,
            step_delta=args.step_delta,
            objective=args.objective,
            mode=args.mode,
            lam=args.lam,
            budget=args.budget,
            kl_target=args.kl_target,
            min_tokens=args.min_tokens,
            max_rounds=args.max_rounds,
            verbose=True,
        )
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved trajectory ({len(result['trajectory'])} points) to {out_path} in {result['total_time_s']}s")


if __name__ == "__main__":
    main()
