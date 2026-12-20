import numpy as np
import pandas as pd

from poh.harmo import load_stage1
from poh.labsources import distinct_results, lab_sources, mark_copies
from poh.stress import result_groups, shift_events


def _ev(rows):
    return pd.DataFrame(rows, columns=["stay_id", "lab", "t_hours", "value", "source", "source_id"])


def test_copy_needs_same_value_and_nearby_time():
    ev = _ev(
        [
            ("1", "Creatinine", 2.0, 1.20, "LABEVENTS", "50912"),
            ("1", "Creatinine", 2.5, 1.20, "CHARTEVENTS", "220615"),  # copy
            ("1", "Creatinine", 5.0, 1.20, "CHARTEVENTS", "220615"),  # same value, 3 h later: not a copy
            ("1", "Creatinine", 2.2, 1.40, "CHARTEVENTS", "220615"),  # other value: not a copy
            ("2", "Creatinine", 2.5, 1.20, "CHARTEVENTS", "220615"),  # other stay: not a copy
            ("1", "Creatinine", 2.1, 1.20, "LABEVENTS", "50912"),  # lab rows are never copies
        ]
    )
    assert mark_copies(ev).tolist() == [False, True, False, False, False, False]


def test_copies_from_any_other_table_count():
    ev = _ev([("1", "Glucose", 3.0, 110.0, "LAB", "x"), ("1", "Glucose", 3.0, 110.0, "NURSECHARTING", "y")])
    assert mark_copies(ev).tolist() == [False, True]


def test_chart_only_lab_has_no_copies():
    ev = _ev([("1", "Arterial Partial Pressure of Oxygen", 1.0, 80.0, "CHARTEVENTS", "220224")])
    assert not mark_copies(ev).any()


def test_distinct_results_drops_copies_and_same_time_duplicates():
    ev = _ev(
        [
            ("1", "Creatinine", 2.0, 1.2, "LABEVENTS", "a"),
            ("1", "Creatinine", 2.0, 1.2, "CHARTEVENTS", "b"),  # copy
            ("1", "Creatinine", 2.0, 1.3, "LABEVENTS", "a"),  # revised result at the same time
            ("1", "Arterial Partial Pressure of Oxygen", 1.0, 80.0, "CHARTEVENTS", "c"),  # chart-only lab stays
        ]
    )
    d = distinct_results(ev)
    assert sorted(d["lab"]) == ["Arterial Partial Pressure of Oxygen", "Creatinine"]


def test_rates_counted_three_ways():
    stays = pd.DataFrame({"stay_id": ["1", "2"], "los_hours": [24.0, 100.0]})  # 1 + 2 = 3 patient-days
    ev = _ev(
        [
            ("1", "Creatinine", 2.0, 1.2, "LABEVENTS", "50912"),
            ("1", "Creatinine", 2.0, 1.2, "CHARTEVENTS", "220615"),  # copy
            ("2", "Creatinine", 10.0, 0.9, "LABEVENTS", "50912"),
            ("2", "Creatinine", 60.0, 0.9, "LABEVENTS", "50912"),  # after 48 h: outside the window
            ("2", "Arterial Partial Pressure of Oxygen", 3.0, 90.0, "CHARTEVENTS", "220224"),
        ]
    )
    t = lab_sources(ev, stays)
    cr = t.loc["Creatinine"]
    assert cr["events_lab_table"] == 2 and cr["events_other_tables"] == 1
    assert cr["other_copy_share"] == 1.0
    assert cr["per_day_lab_table_only"] == round(2 / 3, 3)
    assert cr["per_day_all_rows"] == 1.0
    assert cr["per_day_distinct"] == round(2 / 3, 3)
    pao2 = t.loc["Arterial Partial Pressure of Oxygen"]
    assert pao2["per_day_lab_table_only"] == 0.0 and pao2["per_day_distinct"] == round(1 / 3, 3)


def test_load_stage1_counts_each_result_once_from_all_tables(tmp_path):
    d = tmp_path / "MIMIC4"
    (d / "Audit").mkdir(parents=True)
    (d / "Input").mkdir()
    pd.DataFrame({"STAY": ["s1"], "LOS_HOURS": [48.0], "IN_HOSPITAL_MORTALITY": [0]}).to_csv(
        d / "Audit" / "cohort_metadata_NOT_INPUT.csv", index=False
    )
    pd.DataFrame(
        {
            "STAY": ["s1"] * 4,
            "HOURS": [1.0, 1.0, 2.0, 3.0],
            "NAME": ["Lactate", "Lactate", "Arterial Partial Pressure of Oxygen", "Heart Rate"],
            "VALUE": [2.1, 2.1, 85.0, 90.0],
            "SOURCE_TABLE": ["LABEVENTS", "CHARTEVENTS", "CHARTEVENTS", "CHARTEVENTS"],
        }
    ).to_parquet(d / "Input" / "observations.parquet")
    stays, labs = load_stage1(d, site_name="MIMIC-IV")
    assert stays["site"].tolist() == ["MIMIC-IV"]
    assert sorted(labs["lab"]) == ["Arterial Partial Pressure of Oxygen", "Lactate"]  # copy and vital sign gone


def _events_with_copies(n_results=4000):
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 48, n_results))
    v = np.round(rng.permutation(n_results) * 0.01 + 0.5, 2)  # distinct values
    lab = pd.DataFrame({"SAMPLE_ID": 1, "HOURS": t, "EVENT_ID": 10, "VALUE": v})
    copy = lab.assign(HOURS=lab["HOURS"] + 0.1)  # chart copy, 6 minutes later
    other = pd.DataFrame({"SAMPLE_ID": 1, "HOURS": t, "EVENT_ID": 20, "VALUE": v})
    return pd.concat([lab, copy, other], ignore_index=True)


def test_result_groups_pair_each_result_with_its_copy():
    ev = _events_with_copies(200)
    g = result_groups(ev[ev["EVENT_ID"] == 10])
    assert g.nunique() == 200 and (g.value_counts() == 2).all()


def test_thinning_removes_a_result_with_its_copy():
    ev = _events_with_copies()
    out = shift_events(ev, {10: 0.3}, np.random.default_rng(1))
    kept = out[out["EVENT_ID"] == 10]
    assert len(kept) % 2 == 0  # copies leave together
    share = len(kept) / 2 / 4000
    assert abs(share - 0.3) < 0.03  # survival is r, not 1 - (1 - r)^2 = 0.51
    assert (out["EVENT_ID"] == 20).sum() == 4000  # other event types untouched


def test_groups_hold_at_most_two_rows():
    ev = pd.DataFrame({"SAMPLE_ID": 1, "HOURS": [1.0, 1.2, 1.4, 1.6, 9.0], "EVENT_ID": 10, "VALUE": 120.0})
    g = result_groups(ev)
    assert sorted(g.value_counts().tolist()) == [1, 2, 2]  # chain of four -> two pairs; 9 h is alone
