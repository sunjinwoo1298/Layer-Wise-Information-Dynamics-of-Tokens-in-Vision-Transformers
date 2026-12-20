#!/usr/bin/env python3
"""
Phase 5 Gate 3 (P5-DEV, 250 images; CAL only for the conditional V3 step): evaluate each tuned candidate once on P5-DEV, apply the pre-specified advance
rule (protocol_v1 section 6), measure descriptive latency, and write the per-image arrays used to validate the analysis pipeline. P5-CONFIRM is never loaded.
    conda run --no-capture-output -n minor python -u scripts/phase5_gate3_dev.py
"""
import json
import os
import sys
import time

import numpy as np
import timm
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.models.vit_wrapper import ViTWrapper  # noqa: E402
from src.phase5 import sensitivity as sens  # noqa: E402
from src.phase5.data import load_split  # noqa: E402
from src.phase5.methods import make_compressor, run_spec, spec_key  # noqa: E402
from src.phase5.stats import mcnemar_exact  # noqa: E402

P5 = os.path.join(ROOT, "results", "phase5_guided_merging")
G2, G3 = os.path.join(P5, "gate2"), os.path.join(P5, "gate3")
ARR = os.path.join(G3, "per_image_dev")
os.makedirs(ARR, exist_ok=True)
torch.set_num_threads(int(os.environ.get("P5_THREADS", "6")))
BUDGETS = (40, 50, 60, 70)
TOL = 1.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


sel = json.load(open(os.path.join(G2, "selection.json")))["selection"]
p4 = json.load(open(os.path.join(ROOT, "results", "phase4_adaptive_method_benchmark", "frozen_method_configs.json")))["selected"]
p3 = json.load(open(os.path.join(ROOT, "results", "phase3_budget_aware_allocation", "frozen_schedules.json")))["baseline_schedules"]
geo = {int(round(e["budget_target"] * 100)): e for e in p3 if e["family"] == "geometric" and e["structure"] == "2-6-10"}

SPECS = {}                                            # method -> budget -> spec
for B in BUDGETS:
    b = str(B)
    SPECS.setdefault("V0", {})[B] = {"type": "tome", "config": sel["V0"][b]["config"]}
    if sel["V0b"][b] is not None:                       # constant-r ToMe may have no feasible setting at a budget
        SPECS.setdefault("V0b", {})[B] = {"type": "tome", "config": sel["V0b"][b]["config"]}
    SPECS.setdefault("V0P4", {})[B] = {"type": "tome", "config": p4[f"B{B}|tome"]["config"]}
    SPECS.setdefault("V1", {})[B] = {"type": "vec", "vector": sel["V1"][b]["vector"]}
    v2 = sel["V2"][b]
    SPECS.setdefault("V2", {})[B] = {"type": "ag", "config": v2["cfg"], "pi": v2["pi"], "gamma": v2["gamma"]}
    SPECS.setdefault("GEO", {})[B] = {"type": "geo", "schedule": {str(k): int(v) for k, v in geo[B]["schedule"].items()}, "flops_pct": geo[B]["normalized_flops"] * 100}

model = timm.create_model("deit_tiny_patch16_224", pretrained=True).eval()
wrapper = ViTWrapper("deit_tiny_patch16_224", True, None)


def reference(X):
    with torch.no_grad():
        return torch.cat([model(X[i:i + 25]) for i in range(0, len(X), 25)])


def eval_set(split_name, X, y, ref_pred, specs, tag):
    out = {}
    for m, per in specs.items():
        for B, s in per.items():
            k = spec_key(s)
            if k not in out:
                ev = run_spec(model, wrapper, X, s)
                pred = ev["logits"].argmax(1).numpy()
                out[k] = {"pred": pred, "flops_pct": ev["flops_pct"], "aux_flops_per_image": ev["aux_flops_per_image"], "seconds": ev["seconds"],
                          "agree": int((pred == ref_pred).sum()), "top1": int((pred == y).sum()), "logits": ev["logits"]}
                log(f"[{tag}] {m} B{B} {k[:60]} flops={ev['flops_pct']:.2f} agree={out[k]['agree']}/{len(X)} top1={out[k]['top1']}")
    return out


dev = load_split("dev")
Xd, yd = dev["images"], dev["labels"].numpy()
ref_d = reference(Xd)
refp_d = ref_d.argmax(1).numpy()
log(f"P5-DEV n={len(Xd)} unpruned top-1 {(refp_d == yd).sum()}/{len(Xd)}")
res = eval_set("dev", Xd, yd, refp_d, SPECS, "dev")


def counts_for(method, B):
    r = res[spec_key(SPECS[method][B])]
    return r["agree"], r["flops_pct"]


def decide(method):
    rows = {}
    for B in BUDGETS:
        a, f = counts_for(method, B)
        a0, f0 = counts_for("V0", B)
        rows[B] = {"diff_images": a - a0, "diff_pp": 100 * (a - a0) / len(Xd), "flops_pct": f, "v0_flops_pct": f0, "flops_ok": f <= f0 + 0.5 + 1e-9}
    primary_gain = [B for B in (40, 50) if rows[B]["diff_images"] >= 2]
    harmed = [B for B in BUDGETS if rows[B]["diff_images"] <= -2]
    ok_flops = all(r["flops_ok"] for r in rows.values())
    adv = bool(primary_gain) and not harmed and ok_flops
    return {"advances": adv, "primary_budgets_with_gain>=2_images": primary_gain, "budgets_with_loss>=2_images": harmed, "flops_rule_ok_all_budgets": ok_flops, "per_budget": rows}


decision = {"V1": decide("V1"), "V2": decide("V2")}
log("DECISION V1:", decision["V1"]["advances"], decision["V1"]["primary_budgets_with_gain>=2_images"], decision["V1"]["budgets_with_loss>=2_images"])
log("DECISION V2:", decision["V2"]["advances"], decision["V2"]["primary_budgets_with_gain>=2_images"], decision["V2"]["budgets_with_loss>=2_images"])

# ---- conditional V3 (only if BOTH V1 and V2 advance): CAL-only tuning of (pi, gamma) on V1's vectors, then one DEV evaluation ----
v3 = None
if decision["V1"]["advances"] and decision["V2"]["advances"]:
    log("V3 triggered: both V1 and V2 advance")
    cal = load_split("cal")
    Xc, yc = cal["images"], cal["labels"].numpy()
    refp_c = reference(Xc).argmax(1).numpy()
    combos = [(0.0, 0.0)] + [tuple(c) for c in json.load(open(os.path.join(G2, "selection.json")))["selection"]["V3_combos"]]
    v3 = {}
    for B in BUDGETS:
        rows = []
        for (p, g) in combos:
            s = {"type": "vec", "vector": sel["V1"][str(B)]["vector"], "pi": p, "gamma": g}
            ev = run_spec(model, wrapper, Xc, s)
            rows.append({"pi": p, "gamma": g, "agree_cal": int((ev["logits"].argmax(1).numpy() == refp_c).sum())})
        best = max(r["agree_cal"] for r in rows)
        pick = sorted([r for r in rows if r["agree_cal"] == best], key=lambda r: (r["pi"], r["gamma"]))[0]
        v3[B] = {"pick": pick, "cal_rows": rows}
        SPECS.setdefault("V3", {})[B] = {"type": "vec", "vector": sel["V1"][str(B)]["vector"], "pi": pick["pi"], "gamma": pick["gamma"]}
        log(f"V3 B{B} CAL pick {pick}")
    res.update(eval_set("dev", Xd, yd, refp_d, {"V3": SPECS["V3"]}, "dev"))
    decision["V3"] = decide("V3")
    decision["V3"]["cal_selection"] = {str(B): v3[B] for B in BUDGETS}
    log("DECISION V3:", decision["V3"]["advances"])
else:
    log("V3 not triggered")

# ---- discordance rates (for the power update) ----
disc = {}
for m in ("V1", "V2", "V3", "V0b", "V0P4", "GEO"):
    if m in SPECS:
        for B in [b_ for b_ in BUDGETS if b_ in SPECS[m]]:
            a = res[spec_key(SPECS[m][B])]["pred"] == refp_d
            b = res[spec_key(SPECS["V0"][B])]["pred"] == refp_d
            r = mcnemar_exact(a, b)
            disc[f"{m}_vs_V0_B{B}"] = {"discordant_rate": (r["n10"] + r["n01"]) / len(Xd), **r}
dvals = [v["discordant_rate"] for k, v in disc.items() if k.startswith(("V1", "V2", "V3"))]
log("measured discordant rate vs V0 (V1/V2/V3 cells): mean %.3f range %.3f-%.3f" % (np.mean(dvals), min(dvals), max(dvals)))

# ---- descriptive latency (P5-DEV first batch of 25, interleaved with the unpruned reference, 5 rounds after a warm-up) ----
xb = Xd[:25]
lat_specs = [(m, B, SPECS[m][B]) for m in SPECS for B in BUDGETS if m != "GEO" and B in SPECS[m]]
times = {(m, B): [] for m, B, _ in lat_specs}
t_ref = []
for rnd in range(6):
    t0 = time.perf_counter()
    with torch.no_grad():
        model(xb)
    tr = time.perf_counter() - t0
    for m, B, s in lat_specs:
        t0 = time.perf_counter()
        with torch.no_grad():
            from src.phase4.engine import run_compressed
            run_compressed(model, xb, make_compressor(s))
        t = time.perf_counter() - t0
        if rnd > 0:
            times[(m, B)].append(t / tr)
    if rnd > 0:
        t_ref.append(tr)
lat = {f"{m}_B{B}": {"median_ratio_to_unpruned_native": float(np.median(v)), "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))]} for (m, B), v in times.items()}

# ---- save arrays (one file per method x budget; identical specs are saved under each name) and the run manifest used by the analysis script ----
runs = []
for m, per in SPECS.items():
    for B, sp in per.items():
        r = res[spec_key(sp)]
        np.savez_compressed(os.path.join(ARR, f"{m}_B{B}.npz"), pred=r["pred"], top5=r["logits"].topk(5, 1).indices.numpy().astype(np.int16), logits=r["logits"].half().numpy(),
                            flops_pct=r["flops_pct"], aux_flops_per_image=r["aux_flops_per_image"])
        runs.append({"name": f"{m}_B{B}", "method": m, "budget": B, "file": f"{m}_B{B}.npz"})
np.savez_compressed(os.path.join(ARR, "reference_unpruned.npz"), pred=refp_d, labels=yd, ids=np.asarray(dev["ids"]), logits=ref_d.half().numpy())
json.dump({"split": "dev", "runs": runs, "advancing_for_analysis_validation": [m for m in ("V1", "V2", "V3") if m in SPECS], "n": len(Xd)}, open(os.path.join(ARR, "run_manifest.json"), "w"), indent=1)
table = []
for m, per in SPECS.items():
    for B, s in per.items():
        r = res[spec_key(s)]
        table.append({"method": m, "budget": B, "spec": s, "key": spec_key(s), "flops_pct": r["flops_pct"], "agree": r["agree"], "top1": r["top1"], "n": len(Xd),
                      "aux_flops_per_image": r["aux_flops_per_image"]})
json.dump({"n_dev": len(Xd), "unpruned_top1": int((refp_d == yd).sum()), "table": table, "decision": decision, "discordance_vs_V0": disc, "latency_descriptive_dev_only": lat,
           "specs": {m: {str(B): s for B, s in per.items()} for m, per in SPECS.items()}}, open(os.path.join(G3, "dev_results.json"), "w"), indent=1, default=float)
log("GATE3 DEV DONE")
