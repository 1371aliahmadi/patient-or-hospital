import numpy as np
import pandas as pd
import pytest

from poh.alarms import (
    alarm_hours,
    alarms_per_patient_day,
    optimise_threshold_snooze,
    robust_threshold,
    sensitivity,
    simulate_scores,
    threshold_for_budget,
)


def _one_stay():
    # One stay, 24 hours, score climbs 0.0 .. 0.92
    return pd.DataFrame({"stay_id": 1, "hour": np.arange(24.0), "score": np.arange(24) / 25})


def test_snooze_suppresses_repeat_alarms():
    s = _one_stay()
    assert len(alarm_hours(s, 0.5, 0)) == 11  # hours 13..23
    assert list(alarm_hours(s, 0.5, 4)["hour"]) == [13, 17, 21]


def test_threshold_meets_budget_without_labels():
    scores, _ = simulate_scores(n_stays=300, seed=1)
    for budget in (0.5, 1, 3):
        tau = threshold_for_budget(scores, budget, snooze=2)
        assert alarms_per_patient_day(scores, tau, 2) <= budget + 1e-9
        # a slightly lower threshold would break the budget (tau is the smallest feasible)
        assert alarms_per_patient_day(scores, tau - 0.01, 2) > budget or tau == scores["score"].min()


def test_sensitivity_lead_window():
    s = _one_stay()
    events = pd.Series({1: 20.0})
    sens, lead = sensitivity(s, events, 0.5, 0, max_lead=12)
    assert sens == 1.0
    assert lead == pytest.approx(7.0)  # first in-window alarm at hour 13
    sens, _ = sensitivity(s, events, 0.9, 0, max_lead=12)
    assert sens == 0.0  # 0.9 is first reached at hour 23, after onset


def test_more_budget_never_hurts():
    scores, events = simulate_scores(n_stays=400, seed=2)
    sens = [optimise_threshold_snooze(scores, events, b)[0].sensitivity for b in (0.25, 1, 4)]
    assert sens == sorted(sens)


def test_robust_threshold_is_feasible_everywhere():
    base, _ = simulate_scores(n_stays=300, seed=3)
    inflated, _ = simulate_scores(n_stays=300, seed=3, shift=1.0)
    tau, per = robust_threshold({"home": base, "shifted": inflated}, budget=1, snooze=2)
    assert tau == per.max()
    for sc in (base, inflated):
        assert alarms_per_patient_day(sc, tau, 2) <= 1 + 1e-9
