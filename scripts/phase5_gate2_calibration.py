#!/usr/bin/env python3
"""
Phase 5 Gate 2 (P5-CAL ONLY, 250 images): tune V0 (ToMe grid), V0b (constant r), V1 (sensitivity-guided per-layer vector) and V2 (attention-guided merging)
under the equal-effort allowance (<= 400 full evaluations per method, all budgets combined). Resumable: every evaluation is appended to gate2/evals.jsonl.
P5-DEV and P5-CONFIRM are never loaded here.   conda run --no-capture-output -n minor python -u scripts/phase5_gate2_calibration.py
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
from src.phase4.tome import parse_r  # noqa: E402
from src.phase5 import sensitivity as sens  # noqa: E402
from src.phase5.data import load_split  # noqa: E402
from src.phase5.tome_ag import ToMeAG  # noqa: E402

OUT = os.path.join(ROOT, "results", "phase5_guided_merging", "gate2")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get("P5_THREADS", "6")))
BUDGETS = (40, 50, 60, 70)
TOL = 1.0
ALLOW = 400
INFL = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
PI = (0.0, 0.1, 0.2, 0.3)
GAMMA = (0.0, 0.5, 1.0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


d = load_split("cal")
X, y = d["images"], d["labels"].numpy()
n = len(X)
model = timm.create_model("deit_tiny_patch16_224", pretrained=True).eval()
with torch.no_grad():
    ref_logits = torch.cat([model(X[i:i + 25]) for i in range(0, n, 25)])
ref = ref_logits.argmax(1).numpy()
log(f"P5-CAL n={n}; unpruned top-1 {(ref == y).sum()}/{n}")

EV = os.path.join(OUT, "evals.jsonl")
cache = {}
if os.path.exists(EV):
    for line in open(EV):
        r = json.loads(line)
        cache[r["key"]] = r
ledger = sens.Ledger()
used = {"V0": set(), "V1": set(), "V2": set()}


def run(method, key, make, extra=None):
    """One full evaluation on P5-CAL (cached/resumable); returns the record and charges the method's allowance once per unique key."""
    if key not in cache:
        ev = sens.evaluate(model, X, make)
        rec = {"key": key, "flops_pct": ev["flops_pct"], "agree_count": int((ev["pred"] == ref).sum()), "top1_count": int((ev["pred"] == y).sum()),
               "seconds": ev["seconds"], "aux_flops_per_image": ev["aux_flops_per_image"], "leaving": ev["leaving"], **(extra or {})}
        cache[key] = rec
        open(EV, "a").write(json.dumps(rec) + "\n")
        log(f"eval {key} flops={rec['flops_pct']:.2f} agree={rec['agree_count']} ({ev['seconds']:.1f}s)")
    if key not in used[method]:
        used[method].add(key)
        ledger.add(method, cache[key]["seconds"])
    return cache[key]


def tkey(r, infl):
    return f"tome|{r}|{infl}"


def make_tome(r, infl, pi=0.0, gamma=0.0):
    spec = r if infl == 0 else (r, float(infl))
    return lambda: ToMeAG(spec, pi, gamma)


# ---------------- V0: ToMe grid ----------------
t_start = time.time()
grid = [(r, i) for r in range(1, 41) for i in INFL]
flops_of = {c: sens.vec_flops_pct(parse_r(12, c[0] if c[1] == 0 else (c[0], float(c[1])))) for c in grid}
feas = {B: [c for c in grid if abs(flops_of[c] - B) <= TOL + 1e-9] for B in BUDGETS}
log("V0 feasible per budget:", {B: len(v) for B, v in feas.items()})
v0 = {}
for B in BUDGETS:
    for c in feas[B]:
        run("V0", tkey(*c), make_tome(*c), {"method": "tome", "r": c[0], "infl": c[1], "budget": B})


def rank_v0(B, subset=None):
    cs = [c for c in feas[B] if subset is None or subset(c)]
    best = max(cache[tkey(*c)]["agree_count"] for c in cs)
    tie = [c for c in cs if cache[tkey(*c)]["agree_count"] == best or (best - cache[tkey(*c)]["agree_count"]) * 500 < n]
    return sorted(tie, key=lambda c: (abs(flops_of[c] - B), c[0], abs(c[1]), grid.index(c))), best


def full_rank(B, subset=None):
    """All feasible candidates ordered by (agree count desc, FLOPs gap, r, |infl|, gen order) for choosing V2's top-4 base configs."""
    cs = [c for c in feas[B] if subset is None or subset(c)]
    return sorted(cs, key=lambda c: (-cache[tkey(*c)]["agree_count"], abs(flops_of[c] - B), c[0], abs(c[1]), grid.index(c)))


sel = {"V0": {}, "V0b": {}, "V1": {}, "V2": {}}
for B in BUDGETS:
    for name, sub in (("V0", None), ("V0b", lambda c: c[1] == 0)):
        if not [x for x in feas[B] if sub is None or sub(x)]:
            sel[name][str(B)] = None                      # no constant-r setting lies within +-1 pp of this budget: reported as infeasible, never relaxed
            log(f"{name} B{B}: no feasible candidate (infeasible, not relaxed)")
            continue
        ranked, best = rank_v0(B, sub)
        c = ranked[0]
        sel[name][str(B)] = {"config": [c[0], c[1]], **{k: cache[tkey(*c)][k] for k in ("flops_pct", "agree_count", "top1_count")}, "n_candidates": len([x for x in feas[B] if sub is None or sub(x)]),
                             "tie_set_size": len(ranked)}
log("V0 selection:", {B: sel["V0"][str(B)]["config"] for B in map(str, BUDGETS)}, "V0b:", {B: (sel["V0b"][str(B)] or {}).get("config") for B in map(str, BUDGETS)}, "evals used", len(used["V0"]))

# ---------------- V2: attention-guided merging on the top-4 V0 candidates per budget ----------------
combos = [(p, g) for p in PI for g in GAMMA]
v2_detail = {}
for B in BUDGETS:
    cap = min(B + TOL, sel["V0"][str(B)]["flops_pct"] + 0.5)          # amendment A2: variants may not exceed V0's FLOPs by more than 0.5 pp
    top4 = [c for c in full_rank(B) if flops_of[c] <= cap + 1e-9][:4]
    rows = []
    for ci, c in enumerate(top4):
        for (p, g) in combos:
            if (p, g) == (0.0, 0.0):
                rec = cache[tkey(*c)]
                used["V2"].add(tkey(*c))                      # shared with V0 (charged to V2 as well: it consumes V0's ranking)
                ledger.add("V2", rec["seconds"])
            else:
                rec = run("V2", f"ag|{c[0]}|{c[1]}|{p}|{g}", make_tome(c[0], c[1], p, g), {"method": "tome_ag", "r": c[0], "infl": c[1], "pi": p, "gamma": g, "budget": B})
            rows.append({"cfg": [c[0], c[1]], "rank": ci, "pi": p, "gamma": g, "agree_count": rec["agree_count"], "top1_count": rec["top1_count"], "flops_pct": rec["flops_pct"]})
    v2_detail[str(B)] = rows
    best = max(r["agree_count"] for r in rows)
    pick = sorted([r for r in rows if r["agree_count"] == best], key=lambda r: (r["pi"], r["gamma"], r["rank"]))[0]
    sel["V2"][str(B)] = pick
    log(f"V2 B{B}: best {pick} vs V0 {sel['V0'][str(B)]['agree_count']}")
combo_gain = {f"{p}|{g}": int(sum(next(r["agree_count"] for r in v2_detail[str(B)] if r["rank"] == 0 and (r["pi"], r["gamma"]) == (p, g)) -
                                  next(r["agree_count"] for r in v2_detail[str(B)] if r["rank"] == 0 and (r["pi"], r["gamma"]) == (0.0, 0.0)) for B in BUDGETS))
              for (p, g) in combos if (p, g) != (0.0, 0.0)}
top3 = sorted(combo_gain, key=lambda k: (-combo_gain[k], float(k.split("|")[0]), float(k.split("|")[1])))[:3]
sel["V3_combos"] = [[float(k.split("|")[0]), float(k.split("|")[1])] for k in top3]
json.dump({"combo_gain_vs_00_at_V0_top1": combo_gain, "detail": v2_detail}, open(os.path.join(OUT, "v2_detail.json"), "w"), indent=1)

# ---------------- V1: sensitivity tables -> DP candidates -> verification -> refinement ----------------
dpath = os.path.join(OUT, "sensitivity_D.json")
if os.path.exists(dpath):
    D = np.array(json.load(open(dpath))["D"])
    log("V1 tables loaded from disk")
else:
    t0 = time.time()
    D = sens.sensitivity_tables(model, X, ref_logits, lambda rs: ToMeAG(rs, 0.0, 0.0), ledger, log)
    json.dump({"rho": sens.RHO, "D": D.tolist(), "seconds": time.time() - t0}, open(dpath, "w"), indent=1)
used["V1"] |= {f"table|{i}" for i in range(72)}
v1_detail = {}
for B in BUDGETS:
    cap = min(B + TOL, sel["V0"][str(B)]["flops_pct"] + 0.5)                      # amendment A2
    w_t, w_tol = ((B - TOL) + cap) / 2, (cap - (B - TOL)) / 2
    cands = sens.candidate_vectors(D, w_t, w_tol, m_keep=24, k_solves=48, sigma=0.6, seed=B)
    log(f"V1 B{B}: {len(cands)} DP candidates; proxy range {sens.proxy(D, cands[0]):.4f}..{sens.proxy(D, cands[-1]):.4f}")
    rows = []
    for v in cands:
        rec = run("V1", "vec|" + ",".join(map(str, v)), (lambda v=v: ToMeAG(list(v), 0.0, 0.0)), {"method": "v1", "vector": v, "budget": B, "stage": "verify"})
        rows.append({"vector": v, "agree_count": rec["agree_count"], "top1_count": rec["top1_count"], "flops_pct": rec["flops_pct"], "proxy": sens.proxy(D, v), "stage": "verify"})
    key = lambda r: (-r["agree_count"], r["proxy"], abs(r["flops_pct"] - B))
    best = sorted(rows, key=key)[0]
    for v in sens.neighbours(best["vector"], w_t, w_tol, 20, seed=B + 1):
        rec = run("V1", "vec|" + ",".join(map(str, v)), (lambda v=v: ToMeAG(list(v), 0.0, 0.0)), {"method": "v1", "vector": v, "budget": B, "stage": "refine"})
        rows.append({"vector": v, "agree_count": rec["agree_count"], "top1_count": rec["top1_count"], "flops_pct": rec["flops_pct"], "proxy": sens.proxy(D, v), "stage": "refine"})
    pick = sorted(rows, key=key)[0]
    sel["V1"][str(B)] = pick
    v1_detail[str(B)] = rows
    ver = [r["agree_count"] for r in rows if r["stage"] == "verify"]
    log(f"V1 B{B}: pick {pick['vector']} agree={pick['agree_count']} flops={pick['flops_pct']:.2f} (verified range {min(ver)}..{max(ver)}) vs V0 {sel['V0'][str(B)]['agree_count']}")
json.dump(v1_detail, open(os.path.join(OUT, "v1_detail.json"), "w"), indent=1)

# ---------------- ledger + selection ----------------
led = {m: {"full_evaluations": len(used[m]) if m != "V1" else len(used["V1"]), "cpu_seconds_in_evaluations": round(ledger.sec.get(m, 0.0), 1)} for m in ("V0", "V1", "V2")}
led["V2"]["note"] = "includes the V0 evaluations of the top-4 base configs per budget used as V2's (0,0) entries"
for m in led:
    led[m]["within_allowance_400"] = led[m]["full_evaluations"] <= ALLOW
led["wall_seconds_this_invocation"] = round(time.time() - t_start, 1)
json.dump({"selection": sel, "ledger": led, "allowance": ALLOW, "n_cal": n, "seeds": {"candidate_vectors": "budget", "refinement": "budget+1"}},
          open(os.path.join(OUT, "selection.json"), "w"), indent=1)
log("LEDGER", json.dumps(led))
assert all(led[m]["within_allowance_400"] for m in ("V0", "V1", "V2")), "allowance exceeded"
log("GATE2 DONE")
