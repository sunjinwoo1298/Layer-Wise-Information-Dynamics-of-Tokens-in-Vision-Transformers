"""Small local CPU prototype experiment on PatchCamelyon (histopathology)."""

import copy
import io
import sys
import tarfile
import time
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
TOME_ROOT = ROOT / "third_party" / "ToMe"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOME_ROOT) not in sys.path:
    sys.path.insert(0, str(TOME_ROOT))

import tome
from blgm import BLGMConfig, apply
from blgm.importance import compute_cls_importance
from blgm.schedule.cost import analytic_schedule_gflops


def load_pcam_subset(tar_path: Path, transform, n_train: int = 400, n_test: int = 200):
    """Load disjoint train and test subsets from a WebDataset PCam tar shard."""
    tf = tarfile.open(tar_path, "r")
    by_key = {}
    needed = n_train + n_test
    for member in tf:
        if not member.isfile():
            continue
        stem, ext = member.name.rsplit(".", 1)
        entry = by_key.setdefault(stem, {})
        entry[ext] = tf.extractfile(member).read()
        if len(by_key) >= needed + 50 and all(
            ("webp" in v and "cls" in v) for v in list(by_key.values())[:needed]
        ):
            break

    keys = sorted(k for k, v in by_key.items() if "webp" in v and "cls" in v)[:needed]
    imgs, labels, raw_pils = [], [], []
    for k in keys:
        pil = Image.open(io.BytesIO(by_key[k]["webp"])).convert("RGB")
        lbl = int(by_key[k]["cls"].decode().strip())
        imgs.append(transform(pil))
        labels.append(lbl)
        raw_pils.append(pil.resize((224, 224)))

    x_all = torch.stack(imgs, dim=0)
    y_all = torch.tensor(labels, dtype=torch.long)
    return (
        TensorDataset(x_all[:n_train], y_all[:n_train]),
        TensorDataset(x_all[n_train:], y_all[n_train:]),
        raw_pils[n_train:],
    )


def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via rank statistic (Mann-Whitney U)."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    u = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def eval_pcam(model, ds_test, n_layers: int, embed_dim: int, batch_size: int = 32):
    model.eval()
    loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False)
    probs_list, ys_list = [], []
    tc = None
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb)
            probs = F.softmax(logits, dim=-1)[:, 1]
            probs_list.append(probs.numpy())
            ys_list.append(yb.numpy())
            if hasattr(model, "_blgm_info") and model._blgm_info.get("state") is not None:
                tc = list(model._blgm_info["state"].token_counts)

    y_score = np.concatenate(probs_list)
    y_true = np.concatenate(ys_list)
    y_pred = (y_score >= 0.5).astype(np.int64)
    acc = float((y_pred == y_true).mean() * 100.0)
    pos_mask = y_true == 1
    sens = float((y_pred[pos_mask] == 1).mean() * 100.0) if pos_mask.any() else 0.0
    auc = roc_auc_binary(y_true, y_score)
    return acc, sens, auc, tc


def bench_cpu_ms(model, batch_size: int = 16, warmup: int = 2, iters: int = 8):
    x = torch.randn(batch_size, 3, 224, 224)
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(times)
    return med, batch_size / (med / 1000.0)


def save_overlay_plot(model, ds_test, raw_pils, out_path: Path):
    """Visualize protected CLS-attention patches on 2 tumor-positive PCam images."""
    x_test, y_test = ds_test.tensors
    pos_indices = [i for i in range(len(y_test)) if int(y_test[i].item()) == 1][:2]
    if not pos_indices:
        return

    fig, axes = plt.subplots(len(pos_indices), 2, figsize=(8, 4 * len(pos_indices)))
    if len(pos_indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    model.eval()
    for row_i, idx in enumerate(pos_indices):
        xb = x_test[idx : idx + 1]
        with torch.inference_mode():
            t = model.patch_embed(xb)
            t = model._pos_embed(t)
            t = model.norm_pre(t)
            # Extract CLS attention from block 0
            blk0 = model.blocks[0]
            x_n = blk0.norm1(t)
            B, N, C = x_n.shape
            qkv = blk0.attn.qkv(x_n).reshape(B, N, 3, blk0.attn.num_heads, blk0.attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, _ = qkv.unbind(0)
            a_cls = compute_cls_importance(q[:, :, :1, :], k, blk0.attn.scale)[0].numpy()

        attn_map = a_cls.reshape(14, 14)
        top_k_idx = np.argsort(a_cls)[-20:]  # top ~10% protected patches

        axes[row_i, 0].imshow(raw_pils[idx])
        axes[row_i, 0].set_title(f"PCam Tumor Patch #{idx}")
        axes[row_i, 0].axis("off")

        axes[row_i, 1].imshow(raw_pils[idx])
        axes[row_i, 1].imshow(
            np.kron(attn_map, np.ones((16, 16))),
            cmap="jet",
            alpha=0.35,
        )
        for p_idx in top_k_idx:
            r_p, c_p = divmod(int(p_idx), 14)
            rect = patches.Rectangle(
                (c_p * 16, r_p * 16), 16, 16, linewidth=1.5, edgecolor="lime", facecolor="none"
            )
            axes[row_i, 1].add_patch(rect)
        axes[row_i, 1].set_title("CLS Guard Protected Tokens (top 10%, green)")
        axes[row_i, 1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    out_dir = ROOT / "results" / "pcam_prototype"
    out_dir.mkdir(parents=True, exist_ok=True)

    base = timm.create_model("deit_tiny_patch16_224", pretrained=True, num_classes=2)
    data_cfg = timm.data.resolve_model_data_config(base)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    ds_train, ds_test, raw_pils = load_pcam_subset(
        ROOT / "data" / "pcam_demo" / "test" / "0.tar", transform, n_train=400, n_test=200
    )

    # Fine-tune head + last 3 blocks for 4 epochs on CPU
    for p in base.parameters():
        p.requires_grad = False
    for blk in base.blocks[9:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in base.norm.parameters():
        p.requires_grad = True
    for p in base.head.parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW([p for p in base.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-2)
    train_loader = DataLoader(ds_train, batch_size=32, shuffle=True)
    t_ft = time.perf_counter()
    base.train()
    for ep in range(4):
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = F.cross_entropy(base(xb), yb)
            loss.backward()
            opt.step()
        print(f"Fine-tune epoch {ep+1}/4 loss={loss.item():.4f}", flush=True)
    print(f"Fine-tuning completed in {time.perf_counter() - t_ft:.1f}s")

    base.eval()
    n_layers = len(base.blocks)
    embed_dim = base.embed_dim

    def _tome_tc(r_v):
        tc = [197]
        cur = 197
        for _ in range(n_layers):
            cur -= min(r_v, (cur - 1) // 2)
            tc.append(cur)
        return tc

    configs = [
        ("Baseline (r=0)", "base", 0, None),
        ("ToMe (r=8)", "tome", 8, None),
        ("ToMe (r=12)", "tome", 12, None),
        ("BLGM (r=8, w=7, k=2, p=0.1)", "blgm", 8, BLGMConfig(r=8, window=7, reuse_k=2, reuse_mode="rescore", protect_p=0.1)),
        ("BLGM (r=12, w=7, k=2, p=0.1)", "blgm", 12, BLGMConfig(r=12, window=7, reuse_k=2, reuse_mode="rescore", protect_p=0.1)),
        ("BLGM-Sched (S1 r8-equiv)", "blgm", 0, BLGMConfig(r=[0, 0, 4, 0, 20, 0, 34, 22, 46, 27, 16, 0], window=7, reuse_k=2, reuse_mode="rescore", protect_p=0.1)),
    ]

    rows = []
    for name, kind, r_v, cfg in configs:
        m = copy.deepcopy(base).eval()
        if kind == "tome":
            tome.patch.timm(m, prop_attn=True)
            m.r = r_v
            tc = _tome_tc(r_v)
        elif kind == "blgm":
            m = apply(m, cfg, inplace=True).eval()
            tc = None
        else:
            tc = [197] * (n_layers + 1)

        acc, sens, auc, tc_blgm = eval_pcam(m, ds_test, n_layers, embed_dim)
        if tc_blgm is not None:
            tc = tc_blgm
        gflops = analytic_schedule_gflops(tc, embed_dim, num_classes=2)
        lat_ms, ips = bench_cpu_ms(m, batch_size=16)
        rows.append({
            "method": name,
            "acc_pct": round(acc, 2),
            "tumor_sens_pct": round(sens, 2),
            "roc_auc": round(auc, 4),
            "gflops": round(gflops, 4),
            "final_tokens": tc[-1],
            "cpu_lat_ms_bs16": round(lat_ms, 2),
            "cpu_img_per_sec": round(ips, 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "pcam_results.csv", index=False)
    print("\n" + df.to_string(index=False))

    save_overlay_plot(base, ds_test, raw_pils, out_dir / "pcam_overlay.png")
    print(f"\nSaved overlay plot to {out_dir / 'pcam_overlay.png'}")


if __name__ == "__main__":
    main()
