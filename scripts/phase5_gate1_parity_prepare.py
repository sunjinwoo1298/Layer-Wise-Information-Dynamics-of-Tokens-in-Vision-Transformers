#!/usr/bin/env python3
"""Phase 5 Gate 1 (P5-CAL only): write the per-layer merge vectors used for the official-ToMe parity check and decode the CAL/DEV caches."""
import json, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.phase5.data import load_split
from src.phase5 import sensitivity as sens
rng = np.random.RandomState(77)
vecs = {}
for i in range(60):                                   # random valid per-layer vectors (requested == effective) over a range of budgets
    while True:
        v = [int(x) for x in rng.randint(0, 40, size=12)]
        if sens.valid_vector(v) and 30 <= sens.vec_flops_pct(v) <= 90:
            break
    vecs[f"rand{i:02d}"] = v
vecs["tome_like_17_-0.5"] = [int(int(17 * 1.5) + (int(17 * 0.5 * 2) - int(17 * 1.5)) * 0) for _ in range(12)]   # placeholder replaced below
from src.phase4.tome import parse_r
vecs["tome_like_17_-0.5"] = parse_r(12, (17, -0.5))
vecs["tome_like_11_0.5"] = parse_r(12, (11, 0.5))
vecs["constant_8"] = [8] * 12
vecs["front_loaded"] = [30, 25, 20, 15, 10, 8, 6, 4, 3, 2, 1, 0]
vecs["back_loaded"] = [0, 0, 1, 2, 4, 8, 12, 16, 20, 24, 20, 10]
json.dump(vecs, open(os.path.join(ROOT, "results", "phase5_guided_merging", "parity", "vectors.json"), "w"), indent=1)
for s in ("cal", "dev"):
    d = load_split(s)
    print(s, d["images"].shape, len(set(d["labels"].tolist())), flush=True)
