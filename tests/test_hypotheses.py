import numpy as np
import pandas as pd

from poh import hypotheses as h


def _profile(disc_spread, rout_spread, n=40, seed=0):
    rng = np.random.default_rng(seed)
    cols = {}
    for lab in h.DISCRETIONARY:
        cols[lab] = np.exp(rng.normal(0, disc_spread, n))
    for lab in h.ROUTINE:
        cols[lab] = np.exp(rng.normal(1, rout_spread, n))
    return pd.DataFrame(cols)


def test_h1_detects_more_spread_in_discretionary():
    r = h.h1_discretionary_vs_routine(_profile(1.0, 0.2), n_perm=2000)
    assert r["supported"] and r["estimate"] > 0


def test_h1_null_when_equal_spread():
    r = h.h1_discretionary_vs_routine(_profile(0.3, 0.3, seed=1), n_perm=2000)
    assert r["p_value"] > 0.01


def test_log_spread_handles_never_ordered():
    prof = pd.DataFrame({"troponin": [0.0, 0.0, 0.0, 1.0, 2.0]})
    assert np.isfinite(h.log_spread(prof)["troponin"])


def _summary(effect, n=20, seed=0):
    rng = np.random.default_rng(seed)
    dist = rng.uniform(0.2, 2.0, n)
    ctrl = rng.uniform(0.01, 0.02, n)
    hosp = ctrl * (1 + effect * dist) + rng.normal(0, 0.001, n)
    rows = [
        {
            "scenario": "original",
            "kind": "original",
            "site": "",
            "ordering_distance": np.nan,
            h.METRIC: 0.0,
        }
    ]
    for i in range(n):
        rows.append(
            {
                "scenario": f"hospital_{i}",
                "kind": "hospital",
                "site": str(i),
                "ordering_distance": dist[i],
                h.METRIC: hosp[i],
            }
        )
        rows.append(
            {
                "scenario": f"control_{i}",
                "kind": "control",
                "site": str(i),
                "ordering_distance": dist[i],
                h.METRIC: ctrl[i],
            }
        )
    return pd.DataFrame(rows)


def test_h2_and_h3_on_strong_effect():
    s = _summary(effect=1.5)
    assert h.h2_profile_vs_control(s)["verdict"] == "supported"
    assert h.h3_dose_response(s)["supported"]


def test_h2_not_supported_without_effect():
    s = _summary(effect=0.0)
    assert h.h2_profile_vs_control(s)["verdict"] == "not supported"


def test_h4_recovers_negative_slope():
    rng = np.random.default_rng(0)
    d = rng.uniform(0, 2, 60)
    t = pd.DataFrame({"ordering_distance": d, "auroc": 0.85 - 0.05 * d + rng.normal(0, 0.01, 60), "auroc_se": 0.02})
    r = h.h4_meta_regression(t)
    assert r["supported"] and -0.08 < r["estimate"] < -0.02


def test_h5_and_holm():
    assert h.h5_budget_breaches(pd.Series([0.10, 0.11, 0.13, 0.20]))["estimate"] == 0.5
    adj = h.holm(pd.Series({"a": 0.01, "b": 0.04, "c": 0.03}))
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06


def _summary_groups(disc_effect, n=20, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        base = rng.uniform(0.05, 0.1)
        for kind, v in (
            ("disc", base * (1 + disc_effect)),
            ("discctrl", base),
            ("rout", base * 1.02 + rng.normal(0, 0.002)),
            ("routctrl", base),
        ):
            rows.append({"kind": kind, "site": str(i), "ordering_distance": 1.0, h.METRIC: v + rng.normal(0, 0.002)})
    return pd.DataFrame(rows)


def test_h2b_detects_discretionary_effect():
    assert h.h2b_discretionary_vs_routine_labs(_summary_groups(1.0))["supported"]


def test_h2b_null_when_groups_equal():
    assert h.h2b_discretionary_vs_routine_labs(_summary_groups(0.02))["p_value"] > 0.01
