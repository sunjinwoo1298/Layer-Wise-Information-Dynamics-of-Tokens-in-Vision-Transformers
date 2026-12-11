"""Throughput, latency, peak memory, and matching-overhead benchmark script."""

import argparse
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict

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


def get_env_info(device: str) -> Dict[str, str]:
    """Collect hardware, PyTorch, timm, and git commit metadata."""
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
            .decode()
            .strip()
        )
    except Exception:
        commit = "unknown"

    if device.startswith("cuda") and torch.cuda.is_available():
        hw = torch.cuda.get_device_name(0)
    else:
        hw = platform.processor() or platform.machine() or "CPU"

    return {
        "device": device,
        "hardware": hw,
        "torch": torch.__version__,
        "timm": timm.__version__,
        "git_commit": commit,
    }


def run_benchmark(
    model: torch.nn.Module,
    batch_size: int,
    warmup: int,
    iters: int,
    device: str = "cpu",
    use_fp16: bool = False,
    profile: bool = False,
) -> Dict[str, float]:
    """Benchmark throughput (img/s), batch latency (ms), peak memory (MB), and optional profile."""
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if is_cuda else "cpu")
    model = model.eval().to(dev)
    if use_fp16 and is_cuda:
        model = model.half()
        x = torch.randn(batch_size, 3, 224, 224, device=dev, dtype=torch.float16)
    else:
        x = torch.randn(batch_size, 3, 224, 224, device=dev, dtype=torch.float32)

    if hasattr(model, "_blgm_info"):
        model._blgm_info["profile"] = False

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        if is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
        else:
            tracemalloc.start()

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        if is_cuda:
            peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
        else:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = peak_bytes / (1024 ** 2)

    img_s = (batch_size * iters) / max(elapsed, 1e-9)
    latency_ms = (elapsed / max(iters, 1)) * 1000.0

    attn_ms = 0.0
    merge_ms = 0.0
    mlp_ms = 0.0
    if profile and hasattr(model, "_blgm_info"):
        model._blgm_info["profile"] = True
        p_iters = max(5, min(20, iters))
        with torch.inference_mode():
            for _ in range(p_iters):
                _ = model(x)
                st = model._blgm_info["state"]
                if st.profile_stats:
                    attn_ms += st.profile_stats["attn_ms"]
                    merge_ms += st.profile_stats["merge_ms"]
                    mlp_ms += st.profile_stats["mlp_ms"]
        model._blgm_info["profile"] = False
        attn_ms /= p_iters
        merge_ms /= p_iters
        mlp_ms /= p_iters

    return {
        "img_per_sec": img_s,
        "latency_ms": latency_ms,
        "peak_mem_mb": peak_mb,
        "attn_ms": attn_ms,
        "merge_ms": merge_ms,
        "mlp_ms": mlp_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BLGM / ToMe throughput and overhead.")
    parser.add_argument("--model", default="deit_tiny_patch16_224")
    parser.add_argument("--method", choices=["baseline", "tome", "blgm"], default="blgm")
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--reuse-k", type=int, default=1)
    parser.add_argument("--reuse-mode", choices=["cached", "rescore"], default="cached")
    parser.add_argument("--protect-p", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    base = timm.create_model(args.model, pretrained=False).eval()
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
        )
        model = apply(base, cfg, inplace=True)
    else:
        model = base

    env = get_env_info(args.device)
    res = run_benchmark(
        model,
        batch_size=args.batch_size,
        warmup=args.warmup,
        iters=args.iters,
        device=args.device,
        use_fp16=args.fp16,
        profile=args.profile,
    )
    print(
        f"model={args.model} method={args.method} r={args.r} "
        f"img/s={res['img_per_sec']:.2f} latency_ms={res['latency_ms']:.2f} "
        f"peak_mb={res['peak_mem_mb']:.1f} merge_ms={res['merge_ms']:.2f} "
        f"env={env['hardware']} torch={env['torch']} commit={env['git_commit']}"
    )


if __name__ == "__main__":
    main()
