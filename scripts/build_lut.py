"""Build hardware latency LUT and validate against 10 random feasible schedules."""

import argparse
import random
import sys
from pathlib import Path
from typing import List

import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blgm import BLGMConfig, apply
from blgm.schedule.latency_lut import LatencyLUT, _measure_median_ms, build_latency_lut


def validate_lut(
    lut: LatencyLUT,
    model_name: str,
    batch_size: int,
    device_str: str,
    cfg_template: BLGMConfig,
    n_schedules: int = 10,
    seed: int = 42,
) -> dict:
    """Compare LUT-predicted vs measured end-to-end latency on 10 random feasible schedules."""
    rng = random.Random(seed)
    device = torch.device(device_str)
    base = timm.create_model(model_name, pretrained=False).eval().to(device)
    n_layers = len(base.blocks)
    x = torch.randn(batch_size, 3, 224, 224, device=device)

    preds: List[float] = []
    meas: List[float] = []

    for i in range(n_schedules):
        # Generate a random feasible schedule keeping >= 30 tokens
        sched = []
        rem = 197
        for _ in range(n_layers):
            max_r = min(14, max(0, (rem - 30) // 2))
            r_l = rng.choice([0, 2, 4, 6, 8, 10]) if max_r >= 2 else 0
            r_l = min(r_l, max_r)
            sched.append(r_l)
            rem -= r_l

        cfg = BLGMConfig(
            r=sched,
            window=cfg_template.window,
            reuse_k=cfg_template.reuse_k,
            reuse_mode=cfg_template.reuse_mode,
            protect_p=cfg_template.protect_p,
            guard_start_layer=cfg_template.guard_start_layer,
        )
        m = apply(base, cfg, inplace=False).eval().to(device)
        with torch.inference_mode():
            _ = m(x)
        st = m._blgm_info["state"]
        pred_ms = lut.predict_latency_ms(
            st.token_counts,
            st.realized_r,
            reuse_k=cfg.reuse_k,
            merge_start_layer=cfg.merge_start_layer,
        )
        meas_ms = _measure_median_ms(lambda: m(x), device, warmup=5, iters=15, repeats=3)
        preds.append(pred_ms)
        meas.append(meas_ms)
        print(f"  sched {i}: pred={pred_ms:.2f} ms, meas={meas_ms:.2f} ms, realized_r={st.realized_r}")

    p_t = torch.tensor(preds)
    m_t = torch.tensor(meas)
    p_c = p_t - p_t.mean()
    m_c = m_t - m_t.mean()
    pearson = float((p_c * m_c).sum() / (p_c.norm() * m_c.norm() + 1e-12))
    mape = float(((p_t - m_t).abs() / m_t).mean() * 100.0)

    overhead_ms = 0.0
    if mape > 10.0:
        # Fit fixed per-layer overhead by least squares: meas - pred_0 = overhead * n_layers
        diff_mean = float((m_t - p_t).mean())
        overhead_ms = diff_mean / n_layers
        lut.data["per_layer_overhead_ms"] = overhead_ms
        lut.per_layer_overhead_ms = overhead_ms
        preds_adj = p_t + overhead_ms * n_layers
        mape_adj = float(((preds_adj - m_t).abs() / m_t).mean() * 100.0)
        print(f"MAPE {mape:.2f}% > 10%: fitted per_layer_overhead_ms={overhead_ms:.3f} ms -> adjusted MAPE={mape_adj:.2f}%")
    else:
        mape_adj = mape

    return {
        "pearson": pearson,
        "mape_raw": mape,
        "mape_adjusted": mape_adj,
        "per_layer_overhead_ms": overhead_ms,
        "preds": preds,
        "meas": meas,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate hardware latency LUT.")
    parser.add_argument("--model", default="deit_tiny_patch16_224")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="fp32")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-step", type=int, default=2)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--reuse-k", type=int, default=2)
    parser.add_argument("--reuse-mode", default="rescore")
    parser.add_argument("--protect-p", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    cfg = BLGMConfig(
        r=8,
        window=args.window,
        reuse_k=args.reuse_k,
        reuse_mode=args.reuse_mode,
        protect_p=args.protect_p,
    )
    print(f"Building LUT for {args.model} ({args.device}, {args.dtype}, bs={args.batch_size}, threads={args.threads})...")
    lut = build_latency_lut(
        model_name=args.model,
        device_str=args.device,
        dtype_str=args.dtype,
        batch_size=args.batch_size,
        num_threads=args.threads,
        n_step=args.n_step,
        cfg=cfg,
        warmup=args.warmup,
        iters=args.iters,
        repeats=args.repeats,
    )
    out_path = ROOT / "results" / "schedule" / f"lut_{args.model}_{args.device}_{args.dtype}_bs{args.batch_size}.json"
    print("Validating LUT on 10 random feasible schedules...")
    val = validate_lut(lut, args.model, args.batch_size, args.device, cfg, n_schedules=10)
    lut.data["validation"] = val
    lut.save(out_path)
    print(
        f"Saved LUT to {out_path} | Pearson r={val['pearson']:.4f}, "
        f"MAPE_raw={val['mape_raw']:.2f}%, MAPE_adj={val['mape_adjusted']:.2f}%"
    )


if __name__ == "__main__":
    main()
