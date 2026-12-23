import numpy as np
import pandas as pd
import pytest

from poh.bat import (
    DISC_YAIB,
    PLAN_YAIB,
    YAIB_DYNAMIC,
    YaibPreprocessor,
    bat_scenarios,
    grid_from_cohort,
    read_checkpoint,
    replay_grid,
)


def _grid(n=400, seed=0, p_obs=0.3):
    rng = np.random.default_rng(seed)
    X = rng.normal(5, 2, size=(n, len(YAIB_DYNAMIC), 24)).astype(np.float32)
    X[rng.random(X.shape) > p_obs] = np.nan
    return X


def test_replay_keeps_each_observed_cell_with_probability_r_and_touches_nothing_else():
    X = _grid(n=2000)
    lact, hr = YAIB_DYNAMIC.index("lact"), YAIB_DYNAMIC.index("hr")
    Y = replay_grid(X, {"lact": 0.3, "hr": 1.7}, seed=1)
    kept = (~np.isnan(Y[:, lact])).sum() / (~np.isnan(X[:, lact])).sum()
    assert abs(kept - 0.3) < 0.02
    np.testing.assert_array_equal(np.isnan(Y[:, hr]), np.isnan(X[:, hr]))  # ratio > 1 never removes
    others = [j for j, v in enumerate(YAIB_DYNAMIC) if v not in ("lact", "hr")]
    np.testing.assert_array_equal(Y[:, others], X[:, others])
    both = ~np.isnan(Y[:, lact])
    np.testing.assert_array_equal(Y[:, lact][both], X[:, lact][both])  # removal only: no value changed
    np.testing.assert_array_equal(replay_grid(X, {"lact": 0.3}, 7), replay_grid(X, {"lact": 0.3}, 7))
    assert replay_grid(X, None, 0) is X


def test_preprocessing_scales_carries_forward_then_zero_fills():
    X = np.full((2, len(YAIB_DYNAMIC), 24), np.nan, dtype=np.float32)
    k = YAIB_DYNAMIC.index("k")
    X[0, k, 2], X[0, k, 5] = 3.0, 5.0
    X[1, k, 0] = 4.0
    sta = pd.DataFrame({"age": [60.0, 70.0], "sex": ["Male", None], "height": [170.0, np.nan], "weight": [80.0, 90.0]})
    prep = YaibPreprocessor.fit(X, sta)
    assert prep.mean[k] == pytest.approx(4.0) and prep.std[k] == pytest.approx(np.std([3, 5, 4]))
    Z, M, S, T = prep.transform(X, sta)
    z = (np.array([3.0, 5.0]) - 4.0) / np.std([3, 5, 4])
    assert Z[0, k, 0] == 0 and Z[0, k, 1] == 0  # before the first value: TRAIN mean (0 after scaling)
    assert Z[0, k, 2] == pytest.approx(z[0]) and Z[0, k, 4] == pytest.approx(z[0])  # carried forward
    assert Z[0, k, 5] == pytest.approx(z[1]) and Z[0, k, 23] == pytest.approx(z[1])
    assert M[0, k].sum() == 2 and M[0, k, 2] == 1 and M[0, k, 3] == 0
    assert (Z[:, YAIB_DYNAMIC.index("hr")] == 0).all()  # never measured
    assert S.shape == (2, 4) and S[0, 1] == 1.0 and S[1, 1] == 1.0  # Male = 1; missing sex -> mode
    assert S[1, 2] == 0.0  # missing height -> 0 after scaling
    np.testing.assert_array_equal(T, np.arange(24) * 60.0)


def test_grid_from_cohort_places_hours_and_drops_hour_24():
    dyn = pd.DataFrame({"stay_id": [7, 7, 7, 9], "time": pd.to_timedelta([0, 3, 24, 1], unit="h")})
    for v in YAIB_DYNAMIC:
        dyn[v] = np.nan
    dyn.loc[[0, 1, 2], "lact"] = [1.0, 2.0, 9.0]
    sta = pd.DataFrame(
        {"stay_id": [9, 7], "age": [50, 60], "sex": ["Female", "Male"], "height": [1, 2], "weight": [3, 4]}
    )
    X, s = grid_from_cohort(dyn, sta, [7, 9, 11])
    j = YAIB_DYNAMIC.index("lact")
    assert X.shape == (3, 48, 24) and X[0, j, 0] == 1 and X[0, j, 3] == 2 and np.isnan(X[0, j, 1])
    assert np.isnan(X[1]).all() and np.isnan(X[2]).all()  # stay 11 has no rows
    assert list(s["age"].fillna(-1)) == [60, 50, -1]


def test_bat_controls_remove_the_same_expected_number_of_cells():
    labs = [
        "Lactate",
        "pH",
        "Bilirubin",
        "Creatinine",
        "Potassium",
        "Sodium",
        "Glucose",
        "White Blood Cells (Count)",
        "Platelets",
        "Hemoglobin",
        "Magnesium",
        "Arterial Partial Pressure of Oxygen",
        "Troponin T",
        "Troponin I",
    ]
    src = pd.Series(1.0, index=labs)
    hosp = pd.DataFrame([src * 0.5, src * 2.0], index=["a", "b"])
    hosp.loc["a", "Lactate"] = 0.1

    class SS:
        chosen = ["a", "b"]

    SS.hosp, SS.src = hosp, src
    counts = pd.Series(np.arange(1, len(PLAN_YAIB) + 1) * 100.0, index=PLAN_YAIB)
    scen = {(k, s): r for k, s, r in bat_scenarios(SS, counts)}
    for site in ("a", "b"):
        r, c = pd.Series(scen[("hospital", site)]), pd.Series(scen[("control", site)])
        assert set(r.index) == set(PLAN_YAIB)  # troponin I dropped
        assert (r * counts).sum() == pytest.approx((c * counts).sum())
        assert c.nunique() == 1
    rd, cd = pd.Series(scen[("disc", "a")]), pd.Series(scen[("discctrl", "a")])
    assert set(rd.index) == set(DISC_YAIB) and set(cd.index) == set(PLAN_YAIB)
    full = rd.reindex(PLAN_YAIB).fillna(1.0)
    assert (full * counts).sum() == pytest.approx((cd * counts).sum())
    assert scen[("hospital", "b")]["lact"] == 1.0  # removal only: a hospital ordering more keeps everything


def test_read_checkpoint_rebuilds_tensors_without_unpickling(tmp_path):
    torch = pytest.importorskip("torch")
    sd = {"model.w": torch.arange(12, dtype=torch.float32).reshape(3, 4), "model.b": torch.ones(5)}
    sd["model.t"] = sd["model.w"].t()  # non-contiguous view of the same storage
    ck = {"state_dict": sd, "hyper_parameters": {"layers": 2, "pooling": "max"}, "trained_columns": ["stay_id"]}
    torch.save(ck, tmp_path / "m.ckpt")
    hp, out, cols = read_checkpoint(tmp_path / "m.ckpt")
    assert hp == {"layers": 2, "pooling": "max"} and cols == ["stay_id"]
    for k, v in sd.items():
        np.testing.assert_array_equal(out[k], v.numpy())
