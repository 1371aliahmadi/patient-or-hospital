import numpy as np
import pandas as pd
import pytest

from poh.stress import delta_logit, matched_uniform_ratios, rate_ratios, removal_ratios, shift_events


def _events():
    # Stay 1: lab 10 measured 4 times (values 1..4), lab 20 measured once, vital 99 twice.
    return pd.DataFrame(
        {
            "SAMPLE_ID": [1, 1, 1, 1, 1, 1, 1],
            "HOURS": [1.0, 2.0, 3.0, 4.0, 2.5, 1.0, 5.0],
            "EVENT_ID": np.array([10, 10, 10, 10, 20, 99, 99], dtype="uint16"),
            "VALUE": [1.0, 2.0, 3.0, 4.0, 7.0, 80.0, 90.0],
        }
    )


def test_ratio_one_changes_nothing():
    ev = _events()
    out = shift_events(ev, {10: 1.0, 20: 1.0}, np.random.default_rng(0))
    assert len(out) == len(ev)


def test_thinning_to_zero_removes_only_that_lab():
    out = shift_events(_events(), {10: 0.0}, np.random.default_rng(0))
    assert (out["EVENT_ID"] == 10).sum() == 0
    assert (out["EVENT_ID"] == 20).sum() == 1
    assert (out["EVENT_ID"] == 99).sum() == 2


def test_densified_values_stay_within_patient_range():
    rng = np.random.default_rng(1)
    out = shift_events(_events(), {10: 5.0}, rng)
    lab = out[out["EVENT_ID"] == 10]
    assert len(lab) > 4
    assert lab["VALUE"].between(1.0, 4.0).all()
    assert lab["HOURS"].between(0.0, 5.0).all()


def test_expected_thinning_rate():
    ev = pd.concat([_events().assign(SAMPLE_ID=i) for i in range(2000)], ignore_index=True)
    out = shift_events(ev, {10: 0.25}, np.random.default_rng(2))
    kept = (out["EVENT_ID"] == 10).sum() / (ev["EVENT_ID"] == 10).sum()
    assert kept == pytest.approx(0.25, abs=0.03)


def test_rate_ratios_and_matched_control():
    src = pd.Series({"Lactate": 0.5, "Sodium": 2.0, "Troponin I": 0.0})
    tgt = pd.Series({"Lactate": 0.05, "Sodium": 2.0})
    r = rate_ratios(tgt, src)
    assert "Troponin I" not in r
    assert r["Lactate"] == pytest.approx(0.1)
    m = matched_uniform_ratios(r, pd.Series({"Lactate": 100, "Sodium": 400}))
    assert m.nunique() == 1
    assert m.iloc[0] == pytest.approx((0.1 * 100 + 1.0 * 400) / 500)


def test_removal_ratios_never_add():
    src = pd.Series({"Lactate": 0.5, "Sodium": 2.0})
    r = removal_ratios(pd.Series({"Lactate": 2.0, "Sodium": 1.0}), src)
    assert r["Lactate"] == 1.0 and r["Sodium"] == pytest.approx(0.5)


def test_matched_control_over_all_labs():
    r = pd.Series({"Lactate": 0.2})  # only lactate thinned
    counts = pd.Series({"Lactate": 100, "Sodium": 300})
    m = matched_uniform_ratios(r, counts, labs=["Lactate", "Sodium"])
    assert set(m.index) == {"Lactate", "Sodium"} and m.nunique() == 1
    # same expected events kept: 0.2*100 + 300 = 320 of 400
    assert m.iloc[0] == pytest.approx(320 / 400)


def test_delta_logit():
    assert delta_logit(0.5, 0.5) == pytest.approx(0.0)
    assert delta_logit(0.75, 0.5) == pytest.approx(np.log(3))
    assert np.isfinite(delta_logit(1.0, 0.0))


def test_scenario_dataset_removes_whole_event_types(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from poh.deepehr_run import make_scenario_dataset

    src = tmp_path / "src"
    (src / "INPUT" / "events").mkdir(parents=True)
    pd.DataFrame({"SAMPLE_ID": [1, 2, 3], "PARTITION": ["TEST", "TEST", "TRAIN"]}).to_csv(
        src / "train_test.csv", index=False
    )
    pd.DataFrame({"EVENT_ID": [10, 20], "TYPE": ["OBS", "MED"]}).to_csv(src / "INPUT" / "event_types.csv", index=False)
    (src / "INPUT" / "manifest.json").write_text("{}")
    pd.DataFrame({"SAMPLE_ID": [1, 2, 3]}).to_parquet(src / "INPUT" / "static.parquet")
    ev = pd.DataFrame(
        {
            "SAMPLE_ID": [1, 1, 2, 3],
            "HOURS": [1.0, 2.0, 3.0, 4.0],
            "EVENT_ID": [10, 20, 20, 10],
            "VALUE": [1.0, 5.0, 6.0, 2.0],
        }
    )
    pq.write_table(pa.Table.from_pandas(ev, preserve_index=False), src / "INPUT" / "events" / "part-0.parquet")
    dst = tmp_path / "dst"
    make_scenario_dataset(src, dst, {1, 2}, {20: 0.0}, seed=0)
    out = pd.read_parquet(dst / "INPUT" / "events" / "part-0.parquet")
    assert out["EVENT_ID"].tolist() == [10]  # MED gone, TRAIN stay 3 not copied
    assert pd.read_csv(dst / "train_test.csv")["SAMPLE_ID"].tolist() == [1, 2]
