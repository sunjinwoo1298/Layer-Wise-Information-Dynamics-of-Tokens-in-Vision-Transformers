"""Select operating points on `select`, evaluate on `dev` with paired stats, ablations S0-S5, and plots."""

import argparse
import copy
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from blgm.schedule.cost import analytic_schedule_gflops
from blgm.schedule.latency_lut import LatencyLUT
from blgm.schedule.objective import kl_divergence_to_teacher


def _exact_mcnemar_p(b_only: int, c_only: int) -> float:
    """Two-sided exact McNemar test p-value from discordant counts."""
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    # Binomial(n, 0.5) two-sided tail
    p_tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return min(1.0, 2.0 * p_tail)


def _paired_bootstrap_ci(
    correct_a: torch.Tensor,
    correct_b: torch.Tensor,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean_diff_pct, ci_lo_pct, ci_hi_pct) for (A - B)."""
    n = correct_a.shape[0]
    diff = (correct_a.float() - correct_b.float()) * 100.0
    mean_diff = float(diff.mean().item())
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n, (n_resamples, n), generator=gen)
    boot_means = diff[idx].mean(dim=1)
    lo = float(torch.quantile(boot_means, 0.025).item())
    hi = float(torch.quantile(boot_means, 0.975).item())
    return mean_diff, lo, hi


def _eval_model_on_images(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor] = None,
    batch_size: int = 32,
) -> Dict:
    """Evaluate top-1, per-image correctness, KL to teacher, realized_r, token_counts."""
    model.eval()
    logits_list = []
    realized_r = None
    token_counts = None
    with torch.inference_mode():
        for i in range(0, images.shape[0], batch_size):
            xb = images[i : i + batch_size]
            out = model(xb)
            logits_list.append(out)
            if hasattr(model, "_blgm_info") and model._blgm_info.get("state") is not None:
                st = model._blgm_info["state"]
                realized_r = list(st.realized_r)
                token_counts = list(st.token_counts)

    logits = torch.cat(logits_list, dim=0)
    preds = logits.argmax(dim=-1)
    correct = preds == labels
    top1 = float(correct.float().mean().item() * 100.0)
    kl = (
        kl_divergence_to_teacher(teacher_logits, logits)
        if teacher_logits is not None
        else 0.0
    )
    return {
        "top1": top1,
        "correct": correct,
        "kl": kl,
        "realized_r": realized_r,
        "token_counts": token_counts,
        "logits": logits,
    }


def _interleaved_benchmark(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    batch_size: int = 16,
    rounds: int = 5,
    warmup: int = 5,
    iters: int = 20,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Measure median & IQR latency (ms) and img/s with A, B, A, B interleaving."""
    x = torch.randn(batch_size, 3, 224, 224)
    model_a.eval()
    model_b.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model_a(x)
            _ = model_b(x)

        times_a: List[float] = []
        times_b: List[float] = []
        for _ in range(rounds):
            for m, t_list in [(model_a, times_a), (model_b, times_b)]:
                round_samples = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    _ = m(x)
                    round_samples.append((time.perf_counter() - t0) * 1000.0)
                t_list.append(statistics.median(round_samples))

    def _stats(samples: List[float]) -> Dict[str, float]:
        t_s = torch.tensor(samples)
        med = float(torch.median(t_s).item())
        q25 = float(torch.quantile(t_s, 0.25).item())
        q75 = float(torch.quantile(t_s, 0.75).item())
        return {
            "lat_med_ms": med,
            "lat_iqr_ms": q75 - q25,
            "img_per_sec": batch_size / (med / 1000.0),
        }

    return _stats(times_a), _stats(times_b)


def _make_blgm(base: torch.nn.Module, cfg: BLGMConfig) -> torch.nn.Module:
    m = copy.deepcopy(base).eval()
    return apply(m, cfg, inplace=True)


def _make_tome(base: torch.nn.Module, r: int) -> torch.nn.Module:
    m = copy.deepcopy(base).eval()
    tome.patch.timm(m, prop_attn=True)
    m.r = r
    return m


def _tome_token_counts(n_layers: int, r: int) -> List[int]:
    counts = [197]
    cur = 197
    for _ in range(n_layers):
        step = min(r, (cur - 1) // 2)
        cur -= step
        counts.append(cur)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Select operating points, evaluate on dev, run ablations & plots.")
    parser.add_argument("--model", default="deit_tiny_patch16_224")
    parser.add_argument("--cal-data", default="data/p5_cal_cache.pt")
    parser.add_argument("--dev-data", default="data/p5_dev_cache.pt")
    parser.add_argument("--search-n", type=int, default=96)
    parser.add_argument("--lut", default="results/schedule/lut_deit_tiny_patch16_224_cpu_fp32_bs16.json")
    parser.add_argument("--traj-s1", default="results/schedule/trajectory_deit_tiny_s1.json")
    parser.add_argument("--traj-s2", default="")
    parser.add_argument("--traj-s3", default="")
    parser.add_argument("--traj-s4", default="")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bench-bs", type=int, default=16)
    parser.add_argument("--out-dir", default="results/schedule")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_blob = torch.load(ROOT / args.cal_data, map_location="cpu", weights_only=False)
    dev_blob = torch.load(ROOT / args.dev_data, map_location="cpu", weights_only=False)

    sel_imgs = cal_blob["images"][args.search_n :]
    sel_labels = cal_blob["labels"][args.search_n :]
    dev_imgs = dev_blob["images"]
    dev_labels = dev_blob["labels"]

    base = timm.create_model(args.model, pretrained=True).eval()
    n_layers = len(base.blocks)
    embed_dim = base.embed_dim
    lut = LatencyLUT.load(ROOT / args.lut)

    with open(ROOT / args.traj_s1, "r", encoding="utf-8") as f:
        s1_data = json.load(f)
    traj = s1_data["trajectory"]
    cfg_dict = s1_data["config"]

    def _cfg_from_r(r_val, protect_p=cfg_dict["protect_p"]) -> BLGMConfig:
        return BLGMConfig(
            r=r_val,
            window=cfg_dict["window"],
            reuse_k=cfg_dict["reuse_k"],
            reuse_mode=cfg_dict["reuse_mode"],
            protect_p=protect_p,
            guard_start_layer=cfg_dict["guard_start_layer"],
            merge_start_layer=cfg_dict["merge_start_layer"],
            fallback=cfg_dict["fallback"],
        )

    # Teacher logits on dev
    teacher_dev = _eval_model_on_images(base, dev_imgs, dev_labels)["logits"]

    # 1. Evaluate ToMe r in {8, 12, 16} on `select` and `dev`
    tome_sel = {}
    tome_dev = {}
    tome_lat_pred = {}
    for r_val in [8, 12, 16]:
        m_t = _make_tome(base, r_val)
        tome_sel[r_val] = _eval_model_on_images(m_t, sel_imgs, sel_labels)
        tome_dev[r_val] = _eval_model_on_images(m_t, dev_imgs, dev_labels, teacher_logits=teacher_dev)
        tc_t = _tome_token_counts(n_layers, r_val)
        r_t = [tc_t[i] - tc_t[i + 1] for i in range(n_layers)]
        tome_lat_pred[r_val] = lut.predict_latency_ms(tc_t, r_t, reuse_k=1)

    # 2. Evaluate ~12 sampled points along S1 trajectory on `select` to pick operating points
    sample_indices = sorted(
        set([0] + list(range(5, len(traj), max(1, len(traj) // 15))) + [len(traj) - 1])
    )
    sel_points = []
    for idx in sample_indices:
        pt = traj[idx]
        m_b = _make_blgm(base, _cfg_from_r(pt["r"]))
        ev = _eval_model_on_images(m_b, sel_imgs, sel_labels)
        sel_points.append({**pt, "idx": idx, "sel_top1": ev["top1"]})

    # Operating-point selection on `select` (never `dev`!)
    selected_ops: List[Tuple[str, int, Dict]] = []
    for r_tome in [8, 12, 16]:
        t_acc = tome_sel[r_tome]["top1"]
        t_lat = tome_lat_pred[r_tome]
        # Matched accuracy: cheapest by predicted latency with sel_top1 >= t_acc
        feasible_acc = [p for p in sel_points if p["sel_top1"] >= t_acc]
        if feasible_acc:
            best_acc_pt = min(feasible_acc, key=lambda p: p["pred_latency_ms"])
        else:
            best_acc_pt = max(sel_points, key=lambda p: p["sel_top1"])
        selected_ops.append((f"matched_acc_r{r_tome}", r_tome, best_acc_pt))

        # Matched cost: closest predicted latency to ToMe
        best_cost_pt = min(sel_points, key=lambda p: abs(p["pred_latency_ms"] - t_lat))
        selected_ops.append((f"matched_cost_r{r_tome}", r_tome, best_cost_pt))

    # 3. Evaluate operating points on `dev` + interleaved benchmarks + paired stats
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
            .decode()
            .strip()
        )
    except Exception:
        commit = "unknown"
    hw = platform.processor() or platform.machine() or "CPU"

    summary_rows = []
    op_schedules_for_heatmap = {}

    for op_name, r_tome, pt in selected_ops:
        m_s1 = _make_blgm(base, _cfg_from_r(pt["r"]))
        m_tome = _make_tome(base, r_tome)

        ev_s1 = _eval_model_on_images(m_s1, dev_imgs, dev_labels, teacher_logits=teacher_dev)
        ev_tome = tome_dev[r_tome]

        b_s1, b_tome = _interleaved_benchmark(m_s1, m_tome, batch_size=args.bench_bs)
        tc_s1 = ev_s1["token_counts"]
        tc_tome = _tome_token_counts(n_layers, r_tome)
        gf_s1 = analytic_schedule_gflops(tc_s1, embed_dim)
        gf_tome = analytic_schedule_gflops(tc_tome, embed_dim)

        c_a = ev_s1["correct"]
        c_b = ev_tome["correct"]
        b_only = int((c_a & ~c_b).sum().item())
        c_only = int((~c_a & c_b).sum().item())
        mcnemar_p = _exact_mcnemar_p(b_only, c_only)
        diff_pct, ci_lo, ci_hi = _paired_bootstrap_ci(c_a, c_b)

        op_schedules_for_heatmap[op_name] = ev_s1["realized_r"]

        summary_rows.append(
            {
                "method": f"S1_{op_name}",
                "op_point": op_name,
                "tome_ref_r": r_tome,
                "dev_top1": round(ev_s1["top1"], 2),
                "tome_dev_top1": round(ev_tome["top1"], 2),
                "diff_vs_tome_pp": round(diff_pct, 2),
                "ci95_lo_pp": round(ci_lo, 2),
                "ci95_hi_pp": round(ci_hi, 2),
                "mcnemar_p": round(mcnemar_p, 6),
                "kl_teacher": round(ev_s1["kl"], 5),
                "gflops": round(gf_s1, 4),
                "tome_gflops": round(gf_tome, 4),
                "lat_med_ms": round(b_s1["lat_med_ms"], 2),
                "lat_iqr_ms": round(b_s1["lat_iqr_ms"], 2),
                "img_per_sec": round(b_s1["img_per_sec"], 2),
                "tome_lat_med_ms": round(b_tome["lat_med_ms"], 2),
                "tome_img_per_sec": round(b_tome["img_per_sec"], 2),
                "realized_r": str(ev_s1["realized_r"]),
                "final_tokens": tc_s1[-1],
                "hardware": hw,
                "threads": args.threads,
                "torch": torch.__version__,
                "timm": timm.__version__,
                "git_commit": commit,
            }
        )

    # 4. Ablations S0-S5 at the matched_acc_r8 operating point
    ref_op = next(x for x in selected_ops if x[0] == "matched_acc_r8")[2]
    ref_r_tome = 8
    ref_tome_dev = tome_dev[ref_r_tome]

    ablation_models: List[Tuple[str, torch.nn.Module, Optional[List[int]]]] = [
        ("S0_tome_r8", _make_tome(base, 8), None),
        ("S1_full", _make_blgm(base, _cfg_from_r(ref_op["r"])), ref_op["r"]),
        ("S5_const_blgm_r8", _make_blgm(base, _cfg_from_r(8)), None),
    ]

    # S4: searched WITHOUT guard, then evaluated WITH guard
    if args.traj_s4 and Path(ROOT / args.traj_s4).exists():
        with open(ROOT / args.traj_s4, "r", encoding="utf-8") as f:
            t_s4 = json.load(f)["trajectory"]
        pt_s4 = min(t_s4, key=lambda p: abs(p["gflops"] - ref_op["gflops"]))
        ablation_models.append(("S4_unguarded_search_guarded_eval", _make_blgm(base, _cfg_from_r(pt_s4["r"])), pt_s4["r"]))

    for ab_id, traj_path in [("S2_independent", args.traj_s2), ("S3_flops_obj", args.traj_s3)]:
        if traj_path and Path(ROOT / traj_path).exists():
            with open(ROOT / traj_path, "r", encoding="utf-8") as f:
                t_ab = json.load(f)["trajectory"]
            pt_ab = min(t_ab, key=lambda p: abs(p["gflops"] - ref_op["gflops"]))
            ablation_models.append((ab_id, _make_blgm(base, _cfg_from_r(pt_ab["r"])), pt_ab["r"]))

    for ab_name, ab_m, req_r in ablation_models:
        ev_ab = _eval_model_on_images(ab_m, dev_imgs, dev_labels, teacher_logits=teacher_dev)
        b_ab, _ = _interleaved_benchmark(ab_m, _make_tome(base, 8), batch_size=args.bench_bs)
        tc_ab = ev_ab["token_counts"] if ev_ab["token_counts"] else _tome_token_counts(n_layers, 8)
        gf_ab = analytic_schedule_gflops(tc_ab, embed_dim)
        diff_pct, ci_lo, ci_hi = _paired_bootstrap_ci(ev_ab["correct"], ref_tome_dev["correct"])
        b_only = int((ev_ab["correct"] & ~ref_tome_dev["correct"]).sum().item())
        c_only = int((~ev_ab["correct"] & ref_tome_dev["correct"]).sum().item())
        summary_rows.append(
            {
                "method": ab_name,
                "op_point": "ablation_at_r8",
                "tome_ref_r": 8,
                "dev_top1": round(ev_ab["top1"], 2),
                "tome_dev_top1": round(ref_tome_dev["top1"], 2),
                "diff_vs_tome_pp": round(diff_pct, 2),
                "ci95_lo_pp": round(ci_lo, 2),
                "ci95_hi_pp": round(ci_hi, 2),
                "mcnemar_p": round(_exact_mcnemar_p(b_only, c_only), 6),
                "kl_teacher": round(ev_ab["kl"], 5),
                "gflops": round(gf_ab, 4),
                "tome_gflops": round(analytic_schedule_gflops(_tome_token_counts(n_layers, 8), embed_dim), 4),
                "lat_med_ms": round(b_ab["lat_med_ms"], 2),
                "lat_iqr_ms": round(b_ab["lat_iqr_ms"], 2),
                "img_per_sec": round(b_ab["img_per_sec"], 2),
                "tome_lat_med_ms": 0.0,
                "tome_img_per_sec": 0.0,
                "realized_r": str(ev_ab["realized_r"]),
                "final_tokens": tc_ab[-1],
                "hardware": hw,
                "threads": args.threads,
                "torch": torch.__version__,
                "timm": timm.__version__,
                "git_commit": commit,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    print(summary_df[["method", "dev_top1", "tome_dev_top1", "diff_vs_tome_pp", "gflops", "lat_med_ms", "img_per_sec", "final_tokens"]].to_string(index=False))

    # 5. Plots
    # Plot 1 & 2: Trajectory (10 pts on dev) vs ToMe vs Constant BLGM
    dev_traj_pts = []
    traj_10_idx = sorted(set(list(range(0, len(traj), max(1, len(traj) // 10))) + [len(traj) - 1]))
    for idx in traj_10_idx:
        pt = traj[idx]
        m_b = _make_blgm(base, _cfg_from_r(pt["r"]))
        ev = _eval_model_on_images(m_b, dev_imgs, dev_labels)
        b_res, _ = _interleaved_benchmark(m_b, _make_tome(base, 8), batch_size=args.bench_bs, rounds=3, iters=10)
        dev_traj_pts.append({"gflops": pt["gflops"], "lat_ms": b_res["lat_med_ms"], "top1": ev["top1"]})

    tome_curve = []
    const_curve = []
    for r_v in [4, 8, 12, 16]:
        mt = _make_tome(base, r_v)
        evt = _eval_model_on_images(mt, dev_imgs, dev_labels)
        bt, _ = _interleaved_benchmark(mt, mt, batch_size=args.bench_bs, rounds=3, iters=10)
        tome_curve.append({"gflops": analytic_schedule_gflops(_tome_token_counts(n_layers, r_v), embed_dim), "lat_ms": bt["lat_med_ms"], "top1": evt["top1"]})

        mc = _make_blgm(base, _cfg_from_r(r_v))
        evc = _eval_model_on_images(mc, dev_imgs, dev_labels)
        bc, _ = _interleaved_benchmark(mc, mt, batch_size=args.bench_bs, rounds=3, iters=10)
        const_curve.append({"gflops": analytic_schedule_gflops(evc["token_counts"], embed_dim), "lat_ms": bc["lat_med_ms"], "top1": evc["top1"]})

    for x_key, x_label, fname in [
        ("lat_ms", "Measured Batch Latency (ms, CPU bs=16)", "accuracy_vs_latency.png"),
        ("gflops", "Analytic GFLOPs", "accuracy_vs_gflops.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot([p[x_key] for p in tome_curve], [p["top1"] for p in tome_curve], "k*-", markersize=10, linewidth=2, label="ToMe (r=4,8,12,16)")
        ax.plot([p[x_key] for p in const_curve], [p["top1"] for p in const_curve], "s--", linewidth=1.6, label="Constant-r BLGM")
        ax.plot([p[x_key] for p in dev_traj_pts], [p["top1"] for p in dev_traj_pts], "o-", linewidth=2, label="Searched Schedule (S1)")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Dev Top-1 Accuracy (%) [n=250]")
        ax.set_title(f"Latency-Aware Schedule Search ({args.model})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)

    # Plot 3: Schedule heatmap (layer x operating point)
    if op_schedules_for_heatmap:
        op_names = list(op_schedules_for_heatmap.keys())
        mat = torch.tensor([op_schedules_for_heatmap[k] for k in op_names], dtype=torch.float32).numpy()
        fig, ax = plt.subplots(figsize=(9, 4))
        im = ax.imshow(mat, aspect="auto", cmap="viridis")
        ax.set_xticks(range(n_layers))
        ax.set_xticklabels([f"L{i}" for i in range(n_layers)])
        ax.set_yticks(range(len(op_names)))
        ax.set_yticklabels(op_names)
        ax.set_xlabel("Transformer Layer")
        ax.set_title("Realized Merges per Layer (Schedule Heatmap)")
        fig.colorbar(im, ax=ax, label="realized r_l")
        fig.tight_layout()
        fig.savefig(out_dir / "schedule_heatmap.png", dpi=150)
        plt.close(fig)

    # Plot 4: N_l curves vs ToMe
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(n_layers + 1), _tome_token_counts(n_layers, 8), "k--", label="ToMe r=8")
    ax.plot(range(n_layers + 1), _tome_token_counts(n_layers, 12), "k:", label="ToMe r=12")
    for op_name, r_tome, pt in selected_ops:
        if op_name.startswith("matched_acc"):
            ax.plot(range(n_layers + 1), pt["token_counts"], marker="o", label=op_name)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Token Count N_l")
    ax.set_title("Per-Layer Token Count N_l: Searched Schedules vs ToMe")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "token_counts_vs_tome.png", dpi=150)
    plt.close(fig)

    # Plot 5: LUT predicted vs measured scatter
    if "validation" in lut.data:
        val = lut.data["validation"]
        preds_adj = [p + lut.per_layer_overhead_ms * n_layers for p in val["preds"]]
        meas = val["meas"]
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.scatter(meas, preds_adj, s=60, alpha=0.8)
        lo = min(min(meas), min(preds_adj)) * 0.95
        hi = max(max(meas), max(preds_adj)) * 1.05
        ax.plot([lo, hi], [lo, hi], "r--", label="y = x")
        ax.set_xlabel("Measured Batch Latency (ms)")
        ax.set_ylabel("LUT Predicted Latency (ms)")
        ax.set_title(f"LUT Validation (Pearson r={val['pearson']:.3f}, MAPE={val['mape_adjusted']:.2f}%)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "lut_pred_vs_meas.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
