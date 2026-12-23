import numpy as np
import pandas as pd

from poh.extra_scenarios import BandedRatios, per_lab_scenarios, slug, tertile_bands
from poh.scenarios import replay_test_events


def _events(n_stays=400, per_stay=40):
    rows = []
    for s in range(n_stays):
        for k in range(per_stay):
            rows.append((s, 0.5 * k + 0.01 * (s % 7), 101 if k % 2 else 202, float(k)))
    return pd.DataFrame(rows, columns=["SAMPLE_ID", "HOURS", "EVENT_ID", "VALUE"])


def test_banded_ratios_keep_each_band_at_its_rate():
    ev = _events()
    band = pd.Series(np.arange(400) % 3, index=np.arange(400)).astype(float)
    band.loc[399] = np.nan  # no band: default ratios
    br = BandedRatios(band, {0: {101: 0.2}, 1: {101: 0.8}, 2: {}}, default={101: 0.0})
    out = br.apply(ev, np.random.default_rng(0))
    kept = out[out.EVENT_ID == 101].groupby("SAMPLE_ID").size().reindex(range(400), fill_value=0)
    before = ev[ev.EVENT_ID == 101].groupby("SAMPLE_ID").size()
    share = (kept / before).groupby(band.reindex(kept.index).fillna(-1)).mean()
    assert abs(share[0.0] - 0.2) < 0.03 and abs(share[1.0] - 0.8) < 0.03 and share[2.0] == 1.0
    assert share[-1.0] == 0.0
    assert (out[out.EVENT_ID == 202].shape[0]) == ev[ev.EVENT_ID == 202].shape[0]  # other labs untouched


def test_replay_test_events_accepts_banded_ratios():
    ev = _events(30, 10)
    band = pd.Series(0.0, index=np.arange(30))
    out = replay_test_events([ev], BandedRatios(band, {0: {101: 0.0}}, {}), seed=1)
    assert (out.EVENT_ID == 101).sum() == 0 and (out.EVENT_ID == 202).sum() == 150


def test_tertile_bands_use_reference_cuts_and_keep_nan():
    ref = pd.Series(np.arange(9, dtype=float))
    x = pd.Series([0.0, 4.0, 8.0, np.nan])
    b = tertile_bands(x, ref)
    assert b.iloc[:3].tolist() == [0.0, 1.0, 2.0] and np.isnan(b.iloc[3])


def test_per_lab_scenarios_cover_plan_labs_at_two_levels():
    id_of = {"Lactate": 1, "Sodium": 2, "Other": 3}
    sc = per_lab_scenarios(id_of, ["Lactate", "Sodium", "Other"])
    assert [(k, lab) for k, lab, _, _ in sc] == [
        ("lab00", slug("Lactate")),
        ("lab50", slug("Lactate")),
        ("lab00", slug("Sodium")),
        ("lab50", slug("Sodium")),
    ]
    assert sc[0][2] == {1: 0.0} and sc[0][3] == (0,) and sc[1][3] == (0, 1)
