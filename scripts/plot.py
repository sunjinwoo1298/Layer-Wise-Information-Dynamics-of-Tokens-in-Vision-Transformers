"""Plot accuracy-vs-GFLOPs and accuracy-vs-throughput curves with ToMe overlaid."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_sweeps(csv_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    for model_name, mdf in df.groupby("model"):
        # Select representative curves to avoid clutter while overlaying ToMe
        base_row = mdf[mdf["config_id"] == "B0_baseline"]
        tome_df = mdf[mdf["config_id"] == "T_tome"].sort_values("r")

        # Find best E1, E2, E3 by mean top1
        def best_prefix(prefix: str) -> str:
            sub = mdf[mdf["config_id"].str.startswith(prefix)]
            if sub.empty:
                return ""
            return str(sub.groupby("config_id")["top1"].mean().idxmax())

        selected_ids = [
            cid
            for cid in [
                best_prefix("E1_"),
                best_prefix("E2_"),
                best_prefix("E3_"),
                "C1_random_pair",
                "C2_random_protect",
                "A1_one_to_one",
                "A2_metric_x",
            ]
            if cid
        ]

        for x_col, x_label, fname in [
            ("gflops", "Analytic GFLOPs", f"accuracy_vs_gflops_{model_name}.png"),
            ("img_per_sec", "Throughput (img/s, CPU)", f"accuracy_vs_throughput_{model_name}.png"),
        ]:
            fig, ax = plt.subplots(figsize=(8, 5))
            if not base_row.empty:
                b_y = float(base_row["top1"].iloc[0])
                ax.axhline(b_y, color="gray", linestyle="--", linewidth=1.2, label=f"No merge ({b_y:.1f}%)")

            if not tome_df.empty:
                ax.plot(
                    tome_df[x_col],
                    tome_df["top1"],
                    marker="*",
                    markersize=10,
                    linewidth=2.5,
                    color="black",
                    label="ToMe (official)",
                )

            for cid in selected_ids:
                cdf = mdf[mdf["config_id"] == cid].sort_values("r")
                ax.plot(cdf[x_col], cdf["top1"], marker="o", linewidth=1.6, label=cid)

            ax.set_xlabel(x_label)
            ax.set_ylabel("Top-1 Accuracy (%) [250+250 val]")
            ax.set_title(f"BLGM vs ToMe — {model_name}")
            ax.legend(fontsize=8, loc="best")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / fname, dpi=150)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot BLGM sweep curves.")
    parser.add_argument("--csv", default="results/blgm/sweeps.csv")
    parser.add_argument("--out-dir", default="results/blgm/plots")
    args = parser.parse_args()

    plot_sweeps(Path(args.csv), Path(args.out_dir))
    print(f"Plots saved to {args.out_dir}")


if __name__ == "__main__":
    main()
