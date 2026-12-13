"""Unit tests for seeding, fold pairing, AUC scoring, statistics and the ZZ feature map.

    python -m pytest -q tests
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qmlgwo.config import ExperimentConfig, SMOKE, get_rng, get_seed   # noqa: E402
from qmlgwo.evaluate import fold_hash, make_outer_splits, positive_score   # noqa: E402
from qmlgwo.stats import (corrected_resampled_ttest, gwo_effect_table,   # noqa: E402
                          paired_comparison)


# ---------------------------------------------------------------- seeding --
def test_get_seed_is_stateless():
    a = [get_seed("cv_outer") for _ in range(5)]
    assert len(set(a)) == 1
    assert get_seed("cv_inner", 3) == get_seed("cv_inner", 3)
    assert get_seed("cv_inner", 3) != get_seed("cv_inner", 4)
    assert get_seed("gwo", 0) != get_seed("pso", 0)


def test_get_rng_order_independent():
    x1 = get_rng("gwo", 7).random(4)
    _ = [get_rng("gwo", i).random() for i in range(20)]       # unrelated draws
    x2 = get_rng("gwo", 7).random(4)
    np.testing.assert_array_equal(x1, x2)


def test_seed_identical_across_processes():
    code = ("import sys; sys.path.insert(0, %r); from qmlgwo.config import get_seed;"
            "print(get_seed('cv_inner', 11))" % str(ROOT))
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert int(out) == get_seed("cv_inner", 11)


def test_master_seed_override_changes_stream():
    assert get_seed("cv_outer", 0, 1) != get_seed("cv_outer", 0, 2)


def test_outer_splits_shared_and_reproducible():
    y = np.r_[np.zeros(80, int), np.ones(20, int)]
    cfg = ExperimentConfig()
    s1, s2 = make_outer_splits(y, cfg), make_outer_splits(y, cfg)
    assert len(s1) == cfg.n_outer_folds
    assert [fold_hash(te) for _, te in s1] == [fold_hash(te) for _, te in s2]
    # every repeat is a partition of the data
    for r in range(cfg.n_outer_repeats):
        te = np.concatenate([s1[r * cfg.n_outer_splits + i][1] for i in range(cfg.n_outer_splits)])
        assert sorted(te.tolist()) == list(range(len(y)))


# -------------------------------------------------------------------- AUC --
def test_positive_score_prefers_decision_function():
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import roc_auc_score
    X, y = make_classification(300, 4, random_state=0, weights=[0.7])
    svc = make_pipeline(StandardScaler(), SVC(probability=False)).fit(X, y)
    s, src = positive_score(svc, X)
    assert src == "decision_function"
    assert roc_auc_score(y, s) > 0.5
    # decision_function ordering agrees with predict (sign), by construction
    assert ((s > 0).astype(int) == svc.predict(X)).all()
    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    _, src = positive_score(rf, X)
    assert src == "predict_proba"


# ------------------------------------------------------------------ stats --
def _toy_folds(shift=0.05, hashes=None):
    rng = np.random.default_rng(0)
    rows = []
    for f in range(15):
        base = rng.normal(0.5, 0.02)
        for opt, add in (("default", 0.0), ("gwo", shift)):
            rows.append(dict(dataset="D", model="M", family="classical", reduction="LDA",
                             optimizer=opt, fold=f, f1=base + add + rng.normal(0, 0.005),
                             n_train=800, n_test=200,
                             test_hash=(hashes or {}).get((f, opt), f"h{f}")))
    return pd.DataFrame(rows)


def test_gwo_effect_table_detects_shift():
    t = gwo_effect_table(_toy_folds(0.05))
    assert len(t) == 1 and t.delta.iloc[0] > 0.04 and bool(t.significant.iloc[0])
    assert {"p_nadeau_bengio", "p_nb_holm", "cliffs_delta"}.issubset(t.columns)


def test_corrected_ttest_is_more_conservative():
    from scipy import stats
    rng = np.random.default_rng(1)
    a = rng.normal(0.51, 0.02, 15); b = a - rng.normal(0.01, 0.01, 15)
    _, p_nb = corrected_resampled_ttest(a, b, 800, 200)
    p_naive = stats.ttest_rel(a, b).pvalue
    assert p_nb > p_naive


def test_paired_comparison_rejects_unpaired_folds():
    df = _toy_folds(0.0, hashes={(0, "gwo"): "different"})
    with pytest.raises(ValueError, match="unpaired"):
        paired_comparison(df, "f1")


def test_smoke_preset_budget_consistent():
    assert SMOKE.hpo_budget == SMOKE.gwo_n_wolves * SMOKE.gwo_n_iterations


# --------------------------------------------------------------------------- #
# ZZ feature map: distinct range ends and sign sensitivity                     #
# --------------------------------------------------------------------------- #

def _zz_state(x, reps=1):
    import pennylane as qml
    from qmlgwo.quantum import zz_feature_map
    dev = qml.device("default.qubit", wires=len(x))

    @qml.qnode(dev)
    def c(v):
        zz_feature_map(v, len(x), reps=reps)
        return qml.state()
    return np.asarray(c(np.asarray(x, float)))


def test_zz_map_range_ends_are_distinct():
    a, b = _zz_state([-np.pi / 2]), _zz_state([np.pi / 2])
    fidelity = abs(np.vdot(a, b)) ** 2
    assert fidelity < 0.01


def test_zz_map_distinguishes_sign_for_real_observables():
    from qmlgwo.quantum import QuantumEmbeddingTree
    qdt = QuantumEmbeddingTree(map_reps=2).fit(np.array([[-1.0], [1.0], [-0.5], [0.5]]),
                                               np.array([0, 1, 0, 1]))
    z = qdt._embed(np.array([[-0.7], [0.7]]))
    assert not np.allclose(z[0], z[1])


def test_qsvc_scale_bound_keeps_range_below_wrap():
    from qmlgwo.config import ExperimentConfig
    from qmlgwo.evaluate import build_registry
    space = build_registry(ExperimentConfig()).get("QSVC").space
    hi = [p for p in space.params if p.name == "scale"][0].high
    assert hi <= 1.0
