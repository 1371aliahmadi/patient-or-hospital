import pandas as pd

from poh.labsources import lab_sources, mark_copies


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


def test_chart_only_lab_has_no_copies():
    ev = _ev([("1", "Arterial Partial Pressure of Oxygen", 1.0, 80.0, "CHARTEVENTS", "220224")])
    assert not mark_copies(ev).any()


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
    assert cr["events_lab_table"] == 2 and cr["events_chartevents"] == 1
    assert cr["chart_copy_share"] == 1.0
    assert cr["per_day_lab_table_only"] == round(2 / 3, 3)
    assert cr["per_day_all_rows"] == 1.0
    assert cr["per_day_distinct"] == round(2 / 3, 3)
    pao2 = t.loc["Arterial Partial Pressure of Oxygen"]
    assert pao2["per_day_lab_table_only"] == 0.0 and pao2["per_day_distinct"] == round(1 / 3, 3)
