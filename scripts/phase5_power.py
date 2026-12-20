#!/usr/bin/env python3
"""Phase 5 Gate 0: power / minimum-detectable-effect (MDE) for paired agreement differences at n=250 (dev rule) and n=500 (confirmatory).
Pure arithmetic + simulation; touches no images. d = discordant-pair rate (images where exactly one method agrees with the unpruned prediction).
Variance of the paired difference of agreement proportions ~ d/n (when discordant pairs split near evenly it is slightly smaller)."""
import json
import os

import numpy as np
from scipy.stats import binomtest, norm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "phase5_guided_merging")
os.makedirs(OUT, exist_ok=True)
rng = np.random.RandomState(20260)
res = {"assumption": "MDE_pp = (z_{1-alpha/2} + z_{power}) * sqrt(d / n) * 100; d = discordant rate", "mde_pp": {}, "dev_rule": {}, "exact_mcnemar_power": {}}
for n in (250, 500):
    for d in (0.05, 0.10, 0.15, 0.20):
        for label, alpha in (("a0.05", 0.05), ("holm2", 0.05 / 2), ("holm4", 0.05 / 4), ("holm6", 0.05 / 6)):
            mde = (norm.ppf(1 - alpha / 2) + norm.ppf(0.80)) * np.sqrt(d / n) * 100
            res["mde_pp"][f"n={n},d={d},{label}"] = round(float(mde), 2)
# dev advance rule (>= +0.5 pp point estimate at B40 or B50, on n=250): chance a TRUE-ZERO variant passes at a single budget (sd of the difference = sqrt(d/n))
for d in (0.05, 0.10, 0.15):
    sd = np.sqrt(d / 250) * 100
    res["dev_rule"][f"d={d}"] = {"sd_of_dev_difference_pp": round(float(sd), 2), "P(null variant >= +0.5pp at one budget)": round(float(1 - norm.cdf(0.5 / sd)), 3),
                                 "P(null variant >= +0.5pp at >=1 of 2 independent budgets)": round(float(1 - norm.cdf(0.5 / sd)) * 2 - float(1 - norm.cdf(0.5 / sd)) ** 2, 3)}
    for true in (1.0, 2.0):
        res["dev_rule"][f"d={d}"][f"P(true +{true}pp variant >= +0.5pp at one budget)"] = round(float(1 - norm.cdf((0.5 - true) / sd)), 3)
# exact McNemar power by simulation (n=500): true effect delta pp, discordant rate d, two-sided exact test at alpha
for d in (0.10, 0.15):
    for delta in (2.0, 3.0, 4.0, 5.0):
        p10 = (d + delta / 100) / 2; p01 = (d - delta / 100) / 2             # variant right / ToMe wrong ; ToMe right / variant wrong
        for label, alpha in (("a0.05", 0.05), ("holm4", 0.0125)):
            hit = 0
            sims = 2000
            for _ in range(sims):
                b = rng.binomial(500, p10 + p01)
                x = rng.binomial(b, p10 / (p10 + p01)) if b else 0
                hit += (binomtest(x, b, 0.5).pvalue < alpha) if b else 0
            res["exact_mcnemar_power"][f"n=500,d={d},delta={delta}pp,{label}"] = round(hit / sims, 3)
json.dump(res, open(os.path.join(OUT, "power_analysis.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
