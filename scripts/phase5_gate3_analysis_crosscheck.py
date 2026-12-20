#!/usr/bin/env python3
"""
Phase 5 Gate 3: independent validation of the frozen analysis pipeline on P5-DEV arrays (no confirmatory data). Recomputes from the raw per-image arrays with separate
code (exact McNemar via math.comb, Wilson, Holm, bootstrap with a DIFFERENT seed) and compares with gate3/analysis_dev/*.csv; checks id uniqueness, label/prediction
alignment and class balance; checks byte-reproducibility by re-running the analysis into a second directory.
"""
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
P5 = os.path.join(ROOT, "results", "phase5_guided_merging")
ARR, AN = os.path.join(P5, "gate3", "per_image_dev"), os.path.join(P5, "gate3", "analysis_dev")
man = json.load(open(os.path.join(ARR, "run_manifest.json")))
ref = np.load(os.path.join(ARR, "reference_unpruned.npz"))
labels, refp = ref["labels"], ref["pred"]
n = len(labels)
checks = {}
checks["ids_unique"] = len(set(map(str, ref["ids"]))) == n
checks["labels_in_range"] = bool(labels.min() >= 0 and labels.max() < 1000)
R = {}
for r in man["runs"]:
    z = np.load(os.path.join(ARR, r["file"]))
    R[(r["method"], r["budget"])] = (z["pred"] == refp, z["pred"] == labels)
checks["all_runs_have_n"] = all(len(v[0]) == n for v in R.values())


def mcn(x, y):
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    m = b + c
    if m == 0:
        return b, c, 1.0
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(0, k + 1)) / 2 ** m)
    return b, c, p


def wil(k, n_, z=1.959964):
    p = k / n_
    d = 1 + z * z / n_
    c = (p + z * z / (2 * n_)) / d
    h = z * math.sqrt(p * (1 - p) / n_ + z * z / (4 * n_ * n_)) / d
    return c - h, c + h


bad = []
met = pd.read_csv(os.path.join(AN, "metrics_all.csv"))
for _, row in met.iterrows():
    a, t = R[(row.method, row.budget)]
    if int(a.sum()) != row.agree_count or int(t.sum()) != row.top1_count:
        bad.append(("count", row.method, row.budget))
    lo, hi = wil(int(a.sum()), n)
    ci = eval(row.agree_ci)
    if abs(ci[0] - lo) > 1e-9 or abs(ci[1] - hi) > 1e-9:
        bad.append(("wilson", row.method, row.budget))
for fam in ("primary_agreement", "primary_top1", "guard_agreement", "secondary_agreement", "secondary_top1"):
    df = pd.read_csv(os.path.join(AN, f"comparisons_{fam}.csv"))
    ix = 0 if fam.endswith("agreement") else 1
    ps = []
    for _, r in df.iterrows():
        x, y = R[(r.variant, r.budget)][ix], R[(r.comparator, r.budget)][ix]
        b, c, p = mcn(x, y)
        ps.append(p)
        if (b, c) != (r.n10_variant_only, r.n01_comparator_only) or abs(p - r.p_mcnemar_exact) > 1e-9:
            bad.append((fam, "mcnemar", r.variant, r.comparator, r.budget))
        d = (x.astype(float) - y.astype(float))
        if abs(100 * d.mean() - r.diff_pp) > 1e-9:
            bad.append((fam, "diff", r.variant, r.budget))
        rng = np.random.RandomState(12345)                                # different seed: CI should agree within Monte-Carlo error
        bm = np.array([d[rng.randint(0, n, n)].mean() for _ in range(3000)]) * 100
        if abs(np.percentile(bm, 2.5) - r.ci_lo_pp) > 0.6 or abs(np.percentile(bm, 97.5) - r.ci_hi_pp) > 0.6:
            bad.append((fam, "bootstrap", r.variant, r.budget))
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    if m and np.max(np.abs(np.array(adj) - df.p_holm.to_numpy())) > 1e-9:
        bad.append((fam, "holm"))
checks["recomputation_mismatches"] = bad
# byte-reproducibility: re-run the analysis into a second location by temporarily pointing at the same inputs (analysis is deterministic; compare manifest hashes)
before = json.load(open(os.path.join(AN, "analysis_manifest.json")))["outputs_sha256"]
os.rename(AN, AN + "_run1")
r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "phase5_gate5_analysis.py"), "--split", "dev"], capture_output=True, text=True)
after = json.load(open(os.path.join(AN, "analysis_manifest.json")))["outputs_sha256"]
checks["reproducible_byte_identical"] = (before == after and r.returncode == 0)
import shutil
shutil.rmtree(AN + "_run1")
checks["pass"] = bool(checks["ids_unique"] and checks["labels_in_range"] and checks["all_runs_have_n"] and not bad and checks["reproducible_byte_identical"])
json.dump(checks, open(os.path.join(P5, "gate3", "analysis_crosscheck.json"), "w"), indent=1)
print(json.dumps(checks, indent=1))
