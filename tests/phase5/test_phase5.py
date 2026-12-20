"""Phase 5 tests: merge operator exactness/invariants, analytic counts, DP, statistics, confirmatory guard (temporary directories only)."""
import json
import os
import sys

import numpy as np
import pytest
import timm
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.phase4.engine import flops_pct, run_compressed  # noqa: E402
from src.phase4.tome import ToMe  # noqa: E402
from src.phase5 import data as p5data  # noqa: E402
from src.phase5 import sensitivity as sens  # noqa: E402
from src.phase5 import stats as st  # noqa: E402
from src.phase5.tome_ag import ToMeAG, matching  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return timm.create_model("deit_tiny_patch16_224", pretrained=False).eval()


@pytest.fixture(scope="module")
def imgs():
    g = torch.Generator().manual_seed(1)
    return torch.randn(6, 3, 224, 224, generator=g)


@pytest.mark.parametrize("spec", [8, 16, (11, -0.5), (30, 0.5), [20, 15, 12, 10, 8, 8, 6, 6, 4, 4, 2, 2], 0])
def test_ag_zero_is_bit_identical_to_tome(model, imgs, spec):
    a, ia = run_compressed(model, imgs, ToMe(spec))
    b, ib = run_compressed(model, imgs, ToMeAG(spec, 0.0, 0.0))
    assert torch.equal(a, b) and ia["leaving"] == ib["leaving"]


@pytest.mark.parametrize("pi,gamma", [(0.1, 0.0), (0.3, 0.0), (0.0, 1.0), (0.2, 0.5), (0.3, 1.0)])
def test_ag_keeps_token_counts_and_sizes(model, imgs, pi, gamma):
    spec = (16, 0.0)
    base, ib = run_compressed(model, imgs, ToMe(16))
    comp = ToMeAG(16, pi, gamma)
    lg, ia = run_compressed(model, imgs, comp)
    assert ia["entering"] == ib["entering"] and ia["leaving"] == ib["leaving"]       # same FLOPs as ToMe by construction
    assert torch.isfinite(lg).all()
    assert torch.allclose(comp.size.sum(dim=1), torch.full((len(imgs), 1), 197.0))  # every original token is accounted for exactly once
    assert not torch.equal(lg, base) or (pi == 0 and gamma == 0)


def test_protected_tokens_are_never_merged_sources():
    torch.manual_seed(0)
    B, T, c = 2, 21, 8
    metric = torch.randn(B, T, c)
    metric[:, 2::2] = metric[:, 1:2] + 0.01 * torch.randn(B, (T - 1) // 2, c)        # make everything similar so merges are forced
    prot = torch.tensor([[1, 3], [2, 5]])                                           # A-set indices (>= 1) per image
    merge, r = matching(metric, 4, prot)
    assert r == 4
    eye = torch.eye(T)[None].expand(B, T, T).contiguous()
    out = merge(eye, "sum")                                                          # one-hot rows: an unmerged token stays a unit vector
    for b in range(B):
        rows = {tuple(row.tolist()) for row in out[b] if row.sum() == 1}
        for k in prot[b].tolist():
            e = [0.0] * T
            e[2 * k] = 1.0
            assert tuple(e) in rows


def test_counts_match_engine(model, imgs):
    for spec in (8, 16, (11, -0.5), (30, 0.5)):
        c = ToMe(spec)
        _, info = run_compressed(model, imgs[:1], c)
        ent, lv = sens.counts(c.rs)
        assert ent == info["entering"] and lv == info["leaving"]
        assert abs(sens.vec_flops_pct(c.rs) - flops_pct(info["entering"], info["leaving"])) < 1e-9


def test_valid_vector_rule():
    assert sens.valid_vector([10] * 12)
    assert not sens.valid_vector([16] * 12)          # constant r=16 is clamped by the 50% cap in the last layers (requested != effective)
    assert not sens.valid_vector([99] + [0] * 11)
    assert not sens.valid_vector([-1] + [0] * 11)


def _toy_D():
    D = np.zeros((12, 7))
    for l in range(12):
        D[l, 1:] = (np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5]) ** 2) * (1.0 + 0.3 * (11 - l))      # early layers more sensitive
    return D


def test_dp_vectors_are_valid_in_window_and_beat_constant_r():
    D = _toy_D()
    for target in (40.0, 55.0, 70.0):
        vs = sens.dp_solve(D, target, 1.0)
        assert vs
        for v in vs:
            assert sens.valid_vector(v) and abs(sens.vec_flops_pct(v) - target) <= 1.0 + 0.4       # DP bin rounding <= 0.3 pp
        best_const = min((sens.proxy(D, [r] * 12) for r in range(1, 40) if sens.valid_vector([r] * 12) and abs(sens.vec_flops_pct([r] * 12) - target) <= 1.0), default=None)
        if best_const is not None:
            assert sens.proxy(D, vs[0]) <= best_const + 1e-6


def test_candidates_and_neighbours():
    D = _toy_D()
    cands = sens.candidate_vectors(D, 50.0, 1.0, m_keep=6, k_solves=3, seed=1)
    assert 1 <= len(cands) <= 6
    for v in cands:
        assert sens.valid_vector(v) and abs(sens.vec_flops_pct(v) - 50.0) <= 1.0 + 1e-9
    for i, u in enumerate(cands):
        for w in cands[i + 1:]:
            assert max(abs(a - b) for a, b in zip(u, w)) >= 2
    nb = sens.neighbours(cands[0], 50.0, 1.0, 10, seed=1)
    assert all(sens.valid_vector(v) and abs(sens.vec_flops_pct(v) - 50.0) <= 1.0 + 1e-9 and v != cands[0] for v in nb)
    assert nb == sens.neighbours(cands[0], 50.0, 1.0, 10, seed=1)


def test_stats():
    assert abs(st.wilson(50, 100)[0] - 0.4038) < 1e-3 and abs(st.wilson(50, 100)[1] - 0.5962) < 1e-3
    assert st.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    a = np.array([1] * 30 + [0] * 5 + [1] * 65, bool)
    b = np.array([0] * 30 + [1] * 5 + [1] * 65, bool)
    m = st.mcnemar_exact(a, b)
    assert (m["n10"], m["n01"]) == (30, 5) and m["p"] < 0.001
    assert st.mcnemar_exact(a, a)["p"] == 1.0
    bs = st.paired_bootstrap(a, b, 2000, 42)
    assert bs["ci_lo_pp"] < bs["diff_pp"] < bs["ci_hi_pp"] and bs["diff_pp"] == pytest.approx(25.0)
    assert bs == st.paired_bootstrap(a, b, 2000, 42)


def test_confirm_guard_uses_temp_dirs_only(tmp_path, monkeypatch):
    monkeypatch.setattr(p5data, "P5", str(tmp_path))
    monkeypatch.delenv("PHASE5_CONFIRMATORY", raising=False)
    with pytest.raises(p5data.ConfirmatoryGuardError):
        p5data.load_split("confirm")                                                  # no env var
    monkeypatch.setenv("PHASE5_CONFIRMATORY", "1")
    with pytest.raises(p5data.ConfirmatoryGuardError):
        p5data.load_split("confirm")                                                  # no frozen config
    (tmp_path / "frozen_configs.json").write_text(json.dumps({"file_sha256": {}}))
    (tmp_path / "frozen_configs.sha256").write_text("0" * 64)
    with pytest.raises(p5data.ConfirmatoryGuardError):
        p5data.load_split("confirm")                                                  # hash mismatch
    (tmp_path / "confirmatory_run_done.marker").write_text("{}")
    with pytest.raises(p5data.ConfirmatoryGuardError):
        p5data.load_split("confirm")                                                  # marker exists


def test_frozen_config_detects_dependency_change(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(p5data, "P5", str(tmp_path))
    dep = tmp_path / "dep.py"
    dep.write_text("x = 1")
    monkeypatch.setattr(p5data, "ROOT", str(tmp_path))
    cfg = {"file_sha256": {"dep.py": hashlib.sha256(dep.read_bytes()).hexdigest()}}
    (tmp_path / "frozen_configs.json").write_text(json.dumps(cfg))
    (tmp_path / "frozen_configs.sha256").write_text(hashlib.sha256((tmp_path / "frozen_configs.json").read_bytes()).hexdigest())
    p5data.verify_frozen_config()
    dep.write_text("x = 2")
    with pytest.raises(p5data.ConfirmatoryGuardError):
        p5data.verify_frozen_config()
