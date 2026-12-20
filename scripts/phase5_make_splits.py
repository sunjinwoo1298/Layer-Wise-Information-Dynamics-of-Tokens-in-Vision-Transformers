#!/usr/bin/env python3
"""
Phase 5 Gate 0: build the P5-CAL (250), P5-DEV (250) and P5-CONFIRM (500) manifests.
Class strategy (fixed in advance, documented in protocol_v1.md): eligible classes = classes with >= 1 image never used in Phases 1-4 (995).
Each split draws its own classes WITHOUT replacement with its own seed (CAL 5101: 250 classes, DEV 5202: 250 classes, CONFIRM 5303: 500 classes),
one image per class, so every split is class-balanced (max 1 image/class) over a random class subset; class sets may overlap across splits
(images never do). Reads earlier caches memory-mapped and read-only; writes ONLY under results/phase5_guided_merging/splits/. Refuses to overwrite.
Disjointness is verified by source row AND by SHA-1 of the encoded image bytes against every image used in Phases 1-4 and across the P5 splits.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "phase5_guided_merging", "splits")
PARQUET = os.path.join(ROOT, "data", "imagenet_val_parquet", "data", "*.parquet")
SPLITS = [("p5_cal", 250, 5101), ("p5_dev", 250, 5202), ("p5_confirm", 500, 5303)]


def main():
    if os.path.exists(os.path.join(OUT, "split_summary.json")):
        sys.exit("P5 splits already exist; refusing to overwrite")
    os.makedirs(OUT, exist_ok=True)
    labels, enc = [], []
    for f in sorted(glob.glob(PARQUET)):                      # bounded memory: 500 rows at a time
        for b in pq.ParquetFile(f).iter_batches(batch_size=500, columns=["image", "label"]):
            labels += b.column("label").to_pylist()
            enc += [hashlib.sha1(x["bytes"]).hexdigest() for x in b.column("image").to_pylist()]
    labels = np.array(labels)
    assert len(labels) == 50000 and len(enc) == 50000
    used = set()
    for cache in ("imagenet_class_diverse_subset.pt", "imagenet_confirmatory_2000.pt"):
        used |= set(int(x) for x in torch.load(os.path.join(ROOT, "data", cache), mmap=True, weights_only=False)["source_rows"])
    used |= set(range(250))
    p123 = len(used)
    for nm in ("p4_dev", "p4_confirm"):
        used |= set(pd.read_csv(os.path.join(ROOT, "results", "phase4_adaptive_method_benchmark", "splits", f"{nm}_manifest.csv")).source_row.tolist())
    used_hash = {enc[r] for r in used}
    eligible = [r for r in range(50000) if r not in used and enc[r] not in used_hash]
    by_class = {c: [r for r in eligible if labels[r] == c] for c in range(1000)}
    classes = [c for c in range(1000) if by_class[c]]
    taken, summary = set(), {"phase1to4_rows_excluded": len(used), "phase1to3_rows": p123, "eligible_rows": len(eligible),
                             "eligible_classes": len(classes), "ineligible_classes": [c for c in range(1000) if c not in classes], "splits": {}}
    for name, n, seed in SPLITS:
        rng = np.random.RandomState(seed)
        chosen = [int(c) for c in rng.permutation(classes)[:n]]
        rows = []
        for c in chosen:
            pool = [r for r in by_class[c] if r not in taken]
            rows.append(int(rng.choice(pool)))
        taken |= set(rows)
        df = pd.DataFrame({"position": range(n), "image_id": [f"val_{r:05d}" for r in rows], "source_row": rows, "label": labels[rows],
                           "encoded_image_sha1": [enc[r] for r in rows], "split": name})
        path = os.path.join(OUT, f"{name}_manifest.csv")
        df.to_csv(path, index=False)
        assert df.label.nunique() == n and not (set(rows) & used) and not (set(df.encoded_image_sha1) & used_hash)
        summary["splits"][name] = {"n": n, "seed": seed, "classes": int(df.label.nunique()), "max_per_class": int(df.groupby("label").size().max()),
                                   "ids_sha256": hashlib.sha256(",".join(df.image_id).encode()).hexdigest(),
                                   "manifest_file_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
    allrows = [r for nm, *_ in SPLITS for r in pd.read_csv(os.path.join(OUT, f"{nm}_manifest.csv")).source_row]
    allhash = [enc[r] for r in allrows]
    assert len(set(allrows)) == len(allrows) == 1000 and len(set(allhash)) == 1000        # disjoint by row and by image hash across the three splits
    summary["checks"] = {"disjoint_by_source_row_from_phase1_4": True, "disjoint_by_encoded_sha1_from_phase1_4": True, "disjoint_between_p5_splits_row_and_hash": True,
                         "class_overlap_dev_vs_cal": len(set(pd.read_csv(os.path.join(OUT, 'p5_dev_manifest.csv')).label) & set(pd.read_csv(os.path.join(OUT, 'p5_cal_manifest.csv')).label)),
                         "class_overlap_confirm_vs_cal": len(set(pd.read_csv(os.path.join(OUT, 'p5_confirm_manifest.csv')).label) & set(pd.read_csv(os.path.join(OUT, 'p5_cal_manifest.csv')).label)),
                         "class_overlap_confirm_vs_dev": len(set(pd.read_csv(os.path.join(OUT, 'p5_confirm_manifest.csv')).label) & set(pd.read_csv(os.path.join(OUT, 'p5_dev_manifest.csv')).label))}
    json.dump(summary, open(os.path.join(OUT, "split_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
