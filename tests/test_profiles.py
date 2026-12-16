import numpy as np
import pandas as pd
import pytest

from poh.profiles import (
    clock_profile,
    ordering_profile,
    outcome_gap,
    profile_distance,
    share_of_stays_tested,
    variation_across_sites,
)


@pytest.fixture
def toy():
    # Site 1: two stays, 24 h each. Site 2: one stay of 12 h, and one of 100 h
    # that is cut to the 48 h window.
    stays = pd.DataFrame(
        {
            "stay_id": [1, 2, 3, 4],
            "site": [1, 1, 2, 2],
            "los_hours": [24.0, 24.0, 12.0, 100.0],
            "died": [0.0, 1.0, 0.0, 1.0],
            "admit_clock_hour": [8.0, 8.0, 22.0, 0.0],
        }
    )
    labs = pd.DataFrame(
        {
            "stay_id": [1, 1, 2, 2, 3, 4, 4, 4],
            "lab": ["lactate"] * 8,
            "t_hours": [1.0, 2.0, 3.0, -5.0, 4.0, 10.0, 47.0, 60.0],
        }
    )
    return labs, stays


def test_profile_counts_only_tests_inside_icu_window(toy):
    labs, stays = toy
    p = ordering_profile(labs, stays, ["lactate"], window_hours=48, min_stays=1)
    # Site 1: 3 tests (the one at -5 h is before admission) over 2 patient-days.
    assert p.loc[1, "lactate"] == pytest.approx(3 / 2)
    # Site 2: tests at 4, 10, 47 h count, 60 h is outside the window.
    # Exposure: 12 h + 48 h = 60 h = 2.5 days.
    assert p.loc[2, "lactate"] == pytest.approx(3 / 2.5)


def test_min_stays_drops_small_sites(toy):
    labs, stays = toy
    stays = pd.concat([stays, stays.assign(stay_id=stays.stay_id + 10).query("site == 1")])
    p = ordering_profile(labs, stays, ["lactate"], min_stays=3)
    assert list(p.index) == [1]


def test_lab_never_ordered_is_zero_not_missing(toy):
    labs, stays = toy
    p = ordering_profile(labs, stays, ["lactate", "troponin"], min_stays=1)
    assert (p["troponin"] == 0).all()


def test_share_of_stays_tested(toy):
    labs, stays = toy
    s = share_of_stays_tested(labs, stays, ["lactate"], min_stays=1)
    assert s.loc[1, "lactate"] == 1.0
    assert s.loc[2, "lactate"] == 1.0


def test_clock_profile_rows_sum_to_one_and_wrap_midnight(toy):
    labs, stays = toy
    c = clock_profile(labs, stays, min_stays=1)
    assert np.allclose(c.sum(axis=1), 1.0)
    # Stay 3 admitted 22:00, test at +4 h -> 02:00.
    assert c.loc[2, 2] > 0


def test_outcome_gap_pooled_row(toy):
    labs, stays = toy
    g = outcome_gap(labs, stays, "lactate", min_stays=1)
    # Survivors: stay 1 (2 tests, 1 day) + stay 3 (1 test, 0.5 day) = 3 / 1.5
    assert g.loc["ALL", "survived_per_day"] == pytest.approx(2.0)
    # Died: stay 2 (1 test, 1 day) + stay 4 (2 tests, 2 days) = 3 / 3
    assert g.loc["ALL", "died_per_day"] == pytest.approx(1.0)
    assert g.loc["ALL", "stays"] == 4


def test_variation_and_distance():
    profile = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [1.0, 1.0, 1.0]}, index=[1, 2, 3])
    v = variation_across_sites(profile)
    assert v.index[0] == "a"
    assert v.loc["b", "cv"] == 0
    d = profile_distance(profile, eps=0)
    assert d.loc[1, 1] == 0
    assert d.loc[1, 3] == pytest.approx(np.log(4) / 2)
