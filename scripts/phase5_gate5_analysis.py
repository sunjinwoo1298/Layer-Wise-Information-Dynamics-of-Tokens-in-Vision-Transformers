#!/usr/bin/env python3
"""
Phase 5 frozen analysis. Reads per-image prediction arrays + run_manifest.json and computes (protocol_v1 section 7):
  PRIMARY (agreement): each advancing variant vs V0 at B40/B50 -- exact McNemar p, paired bootstrap 95% CI, Holm over the cells run.
  PRIMARY-top1 (separate Holm family), GUARD (B60/B70, descriptive), SECONDARY (variants and V0 vs V0b, V0P4, GEO; own Holm families, agreement and top-1 separately).
Metrics are never merged: agreement, top-1, analytic FLOPs, auxiliary cost are separate columns.
    --split dev      validates the pipeline on the P5-DEV arrays (outputs under gate3/analysis_dev/; dev numbers are NOT confirmatory evidence)
    --split confirm  confirmatory analysis (verifies this script's own hash and all frozen dependencies first; refuses if outputs exist)
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.phase5.stats import holm, mcnemar_exact, paired_bootstrap, wilson  # noqa: E402

P5 = os.path.join(ROOT, "results", "phase5_guided_merging")
ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "confirm"], required=True)
args = ap.parse_args()
ARR = os.path.join(P5, "gate3", "per_image_dev") if args.split == "dev" else os.path.join(P5, "per_image_results")
OUT = os.path.join(P5, "gate3", "analysis_dev") if args.split == "dev" else os.path.join(P5, "confirmatory_analysis")
BUDGETS = (40, 50, 60, 70)
if args.split == "confirm":
    from src.phase5.data import verify_frozen_config
    verify_frozen_config()                                                    # frozen_configs bytes + every dependency hash (includes THIS script)
    if os.path.exists(os.path.join(OUT, "analysis_manifest.json")):
        sys.exit("confirmatory analysis already exists; refusing to overwrite")
os.makedirs(OUT, exist_ok=True)

man = json.load(open(os.path.join(ARR, "run_manifest.json")))
adv = man["advancing_for_analysis_validation"] if args.split == "dev" else json.load(open(os.path.join(P5, "frozen_configs.json")))["advancing"]
ref = np.load(os.path.join(ARR, "reference_unpruned.npz"))
labels, refp = ref["labels"], ref["pred"]
n = len(labels)
assert len(set(map(str, ref["ids"]))) == n, "duplicate image ids"
R = {}
for r in man["runs"]:
    z = np.load(os.path.join(ARR, r["file"]))
    assert len(z["pred"]) == n
    R[(r["method"], r["budget"])] = {"agree": z["pred"] == refp, "correct": z["pred"] == labels, "flops": float(z["flops_pct"]), "aux": float(z["aux_flops_per_image"])}

rows = [{"method": m, "budget": B, "n": n, "agree_count": int(v["agree"].sum()), "agree_pct": 100 * v["agree"].mean(), "agree_ci": wilson(int(v["agree"].sum()), n),
         "top1_count": int(v["correct"].sum()), "top1_pct": 100 * v["correct"].mean(), "top1_ci": wilson(int(v["correct"].sum()), n), "flops_pct": v["flops"],
         "aux_flops_per_image": v["aux"]} for (m, B), v in sorted(R.items())]
pd.DataFrame(rows).to_csv(os.path.join(OUT, "metrics_all.csv"), index=False)


def compare(a, b, B, metric):
    x, y = R[(a, B)][metric], R[(b, B)][metric]
    mc, bs = mcnemar_exact(x, y), paired_bootstrap(x, y, 10000, 42)
    return {"variant": a, "comparator": b, "budget": B, "metric": "agreement" if metric == "agree" else "top1", "n": n, "variant_count": int(x.sum()), "comparator_count": int(y.sum()),
            **bs, "n10_variant_only": mc["n10"], "n01_comparator_only": mc["n01"], "p_mcnemar_exact": mc["p"],
            "flops_variant": R[(a, B)]["flops"], "flops_comparator": R[(b, B)]["flops"], "flops_rule_ok": R[(a, B)]["flops"] <= R[(b, B)]["flops"] + 0.5 + 1e-9}


def family(pairs, metric):
    out = [compare(a, b, B, metric) for (a, b, B) in pairs]
    adj = holm([o["p_mcnemar_exact"] for o in out]) if out else []
    for o, p in zip(out, adj):
        o["p_holm"] = p
        o["holm_significant_0.05"] = bool(p < 0.05)
    return out


prim = [(v, "V0", B) for v in adv for B in (40, 50) if (v, B) in R]
guard = [(v, "V0", B) for v in adv for B in (60, 70) if (v, B) in R]
sec = []
for B in BUDGETS:
    for a, b in [("V0", "V0b"), ("V0", "V0P4"), ("V0", "GEO")] + [(v, c) for v in adv for c in ("V0b", "V0P4", "GEO")]:
        if (a, B) in R and (b, B) in R:
            sec.append((a, b, B))
res = {"primary_agreement": family(prim, "agree"), "primary_top1": family(prim, "correct"), "guard_agreement": family(guard, "agree"), "guard_top1": family(guard, "correct"),
       "secondary_agreement": family(sec, "agree"), "secondary_top1": family(sec, "correct")}
for k, v in res.items():
    pd.DataFrame(v).to_csv(os.path.join(OUT, f"comparisons_{k}.csv"), index=False)

pa = res["primary_agreement"]
fav_v = [c for c in pa if c["holm_significant_0.05"] and c["diff_pp"] > 0 and c["flops_rule_ok"]]
fav_t = [c for c in pa if c["holm_significant_0.05"] and c["diff_pp"] < 0]
if not pa:
    tier = "No variant advanced: no confirmatory comparison was run."
elif fav_v and not fav_t:
    tier = "POSITIVE: at least one primary cell is Holm-significant in favour of the variant (and none favours V0)."
elif all(c["diff_pp"] > 0 for c in pa) and not fav_v:
    tier = "SUGGESTIVE ONLY: all primary point estimates are positive but none is Holm-significant."
else:
    tier = "NULL / NEGATIVE: no cell supports a variant (mixed or non-positive point estimates, none Holm-significant in favour)."
summary = {"split": args.split, "n": n, "advancing_variants": adv, "tier": tier,
           "caveat": "n=%d: the minimum detectable effect is about 4-6 pp (protocol_v1 section 3); a non-significant result is INCONCLUSIVE, not evidence of no effect." % n,
           "guard_non_inferiority_note": "Non-inferiority at -1.0 pp cannot be established at this n unless the CI lower bound >= -1.0; see comparisons_guard_*.csv (ci_lo_pp).",
           "primary_cells": [(c["variant"], c["budget"], round(c["diff_pp"], 3), round(c["p_holm"], 4)) for c in pa]}
json.dump(summary, open(os.path.join(OUT, "family_summary.json"), "w"), indent=1)

md = [f"# Phase 5 analysis ({args.split}, n = {n})", "", f"**{tier}**", "", summary["caveat"], "",
      "Agreement = agreement with the unpruned model's top-1; top-1 = ground-truth accuracy; kept separate. Differences are variant minus comparator (pp).", ""]
for name in ("primary_agreement", "primary_top1", "guard_agreement", "secondary_agreement"):
    df = pd.DataFrame(res[name])
    md += [f"## {name}", ""]
    if df.empty:
        md += ["(no comparisons)", ""]
    else:
        cols = ["variant", "comparator", "budget", "variant_count", "comparator_count", "diff_pp", "ci_lo_pp", "ci_hi_pp", "p_mcnemar_exact", "p_holm", "flops_rule_ok"]
        d2 = df[[c for c in cols if c in df.columns]].round(4)
        md += ["| " + " | ".join(d2.columns) + " |", "|" + "---|" * len(d2.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in d2.itertuples(index=False)] + [""]
open(os.path.join(OUT, "analysis_report.md"), "w").write("\n".join(md))
hashes = {f: hashlib.sha256(open(os.path.join(OUT, f), "rb").read()).hexdigest() for f in sorted(os.listdir(OUT)) if f != "analysis_manifest.json"}
json.dump({"script": os.path.basename(__file__), "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "outputs_sha256": hashes}, open(os.path.join(OUT, "analysis_manifest.json"), "w"), indent=1)
print(tier)
print(json.dumps(summary["primary_cells"]))
