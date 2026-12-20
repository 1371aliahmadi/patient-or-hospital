"""Hospital ordering profiles: how often each hospital orders each lab test.

An ordering profile is a table with one row per hospital (site) and one column
per lab. Each value is the number of tests per patient-day in the first
`window_hours` of the ICU stay.

Why per patient-day: a hospital with longer stays orders more tests in total
without ordering more often. Dividing by the time each patient was actually in
the ICU during the window (at most `window_hours`) removes that.

All functions take the standard tables described in `poh.eicu`:
    stays: stay_id, site, los_hours, died, admit_clock_hour
    labs:  stay_id, lab, t_hours
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _observed_hours(stays: pd.DataFrame, window_hours: float) -> pd.Series:
    """Hours each stay was in the ICU during [0, window_hours)."""
    return stays["los_hours"].clip(lower=0, upper=window_hours)


def tests_in_window(labs: pd.DataFrame, stays: pd.DataFrame, window_hours: float = 48) -> pd.DataFrame:
    """Lab tests taken while the patient was in the ICU, within the window.

    Tests before ICU admission (negative times) and after discharge are dropped.
    Returns the lab rows joined with their stay's site and outcome.
    """
    s = stays.assign(obs_hours=_observed_hours(stays, window_hours))
    cols = [c for c in ("stay_id", "site", "died", "obs_hours", "admit_clock_hour") if c in s.columns]
    t = labs.merge(s[cols], on="stay_id", how="inner")
    keep = (t["t_hours"] >= 0) & (t["t_hours"] < t["obs_hours"])
    return t[keep].drop(columns="obs_hours")


def sites_with_enough_stays(stays: pd.DataFrame, min_stays: int) -> pd.Index:
    counts = stays["site"].value_counts()
    return counts.index[counts >= min_stays]


def ordering_profile(
    labs: pd.DataFrame,
    stays: pd.DataFrame,
    lab_names: list[str] | None = None,
    window_hours: float = 48,
    min_stays: int = 15,
) -> pd.DataFrame:
    """Tests per patient-day for each site (rows) and lab (columns).

    Sites with fewer than `min_stays` stays are left out, because a rate from a
    handful of patients is mostly noise. A lab that a site never ordered gets 0.
    """
    stays = stays[stays["site"].isin(sites_with_enough_stays(stays, min_stays))]
    stays = stays[_observed_hours(stays, window_hours) > 0]
    t = tests_in_window(labs, stays, window_hours)
    lab_names = sorted(labs["lab"].unique()) if lab_names is None else list(lab_names)

    counts = t.groupby(["site", "lab"]).size().unstack("lab").reindex(columns=lab_names).fillna(0)
    patient_days = _observed_hours(stays, window_hours).groupby(stays["site"]).sum() / 24.0
    counts = counts.reindex(patient_days.index).fillna(0)
    profile = counts.div(patient_days, axis=0)
    profile.index.name = "site"
    profile.columns.name = "lab"
    return profile


def share_of_stays_tested(
    labs: pd.DataFrame,
    stays: pd.DataFrame,
    lab_names: list[str] | None = None,
    window_hours: float = 48,
    min_stays: int = 15,
) -> pd.DataFrame:
    """Share of stays with at least one test of each lab in the window (site x lab).

    This separates two habits: whether a hospital orders a test at all, and how
    often it repeats it once it does.
    """
    stays = stays[stays["site"].isin(sites_with_enough_stays(stays, min_stays))]
    stays = stays[_observed_hours(stays, window_hours) > 0]
    t = tests_in_window(labs, stays, window_hours)
    lab_names = sorted(labs["lab"].unique()) if lab_names is None else list(lab_names)

    tested = t.drop_duplicates(["stay_id", "lab"]).groupby(["site", "lab"]).size().unstack("lab")
    tested = tested.reindex(index=stays["site"].unique(), columns=lab_names).fillna(0)
    n = stays.groupby("site").size()
    return tested.div(n, axis=0).sort_index()


def variation_across_sites(profile: pd.DataFrame) -> pd.DataFrame:
    """How much each lab's ordering rate differs between sites.

    cv: coefficient of variation (std / mean) across sites. Comparable between
        labs that are ordered at very different rates.
    p90_p10_ratio: how many times more often the 90th-percentile site orders it
        than the 10th-percentile site. Easier to say out loud than a CV.
    """
    mean = profile.mean()
    p10, p90 = profile.quantile(0.10), profile.quantile(0.90)
    out = pd.DataFrame(
        {
            "mean_per_day": mean,
            "cv": profile.std(ddof=1) / mean,
            "p10": p10,
            "p90": p90,
            "p90_p10_ratio": p90 / p10.replace(0, np.nan),
        }
    )
    return out.sort_values("cv", ascending=False)


def clock_profile(
    labs: pd.DataFrame, stays: pd.DataFrame, window_hours: float = 48, min_stays: int = 15
) -> pd.DataFrame:
    """Share of each site's tests drawn in each clock hour (sites x 24 hours).

    Clock time = ICU admission clock time + hours since admission. A big peak in
    the early morning is a 'morning round' habit: labs drawn on a schedule, not
    because the patient changed.
    """
    stays = stays[stays["site"].isin(sites_with_enough_stays(stays, min_stays))]
    t = tests_in_window(labs, stays, window_hours)
    hour = np.floor((t["admit_clock_hour"] + t["t_hours"]) % 24).astype(int)
    table = pd.crosstab(t["site"], hour, normalize="index")
    return table.reindex(columns=range(24), fill_value=0.0)


def outcome_gap(
    labs: pd.DataFrame,
    stays: pd.DataFrame,
    lab: str,
    window_hours: float = 48,
    min_stays: int = 15,
) -> pd.DataFrame:
    """Tests per patient-day of one lab, for patients who died vs survived, per site.

    If patients who later die get the test far more often, a model can predict
    death from the fact that a test was ordered, without reading its value. That
    is the shortcut this project is about. The row 'ALL' pools every site.
    Stays with unknown outcome are left out.
    """
    stays = stays[stays["site"].isin(sites_with_enough_stays(stays, min_stays))]
    stays = stays[stays["died"].notna() & (_observed_hours(stays, window_hours) > 0)]
    t = tests_in_window(labs[labs["lab"] == lab], stays, window_hours)

    def rates(group_cols: list[str], s: pd.DataFrame, tt: pd.DataFrame) -> pd.DataFrame:
        n_tests = tt.groupby(group_cols).size()
        days = (_observed_hours(s, window_hours) / 24.0).groupby([s[c] for c in group_cols]).sum()
        n_stays = s.groupby(group_cols).size()
        return pd.DataFrame({"tests": n_tests, "patient_days": days, "stays": n_stays}).fillna({"tests": 0})

    per_site = rates(["site", "died"], stays, t)
    pooled = rates(["died"], stays, t)
    pooled.index = pd.MultiIndex.from_product([["ALL"], pooled.index], names=["site", "died"])
    both = pd.concat([per_site, pooled])
    both["per_day"] = both["tests"] / both["patient_days"]

    wide = both["per_day"].unstack("died").rename(columns={0.0: "survived_per_day", 1.0: "died_per_day"})
    wide["deaths"] = both["stays"].xs(1.0, level="died").reindex(wide.index).fillna(0).astype(int)
    wide["stays"] = both["stays"].groupby(level="site").sum().reindex(wide.index).astype(int)
    wide["rate_ratio"] = wide["died_per_day"] / wide["survived_per_day"]
    return wide


def profile_distance(profile: pd.DataFrame, eps: float = 0.05) -> pd.DataFrame:
    """Distance between every pair of sites' ordering profiles (sites x sites).

    Mean absolute difference of log rates across labs, so 'twice as often' counts
    the same for a rare test as for a common one. `eps` avoids log(0) for labs a
    site never ordered. This is the 'how different are their habits' axis that
    later results are plotted against.
    """
    logp = np.log(profile + eps)
    a = logp.to_numpy()
    d = np.abs(a[:, None, :] - a[None, :, :]).mean(axis=2)
    return pd.DataFrame(d, index=profile.index, columns=profile.index)


def distance_to_source(source: pd.Series, profiles: pd.DataFrame, eps: float = 0.05) -> pd.Series:
    """Ordering distance of each site in `profiles` from the `source` profile (e.g. MIMIC-IV).

    Uses only the labs the source orders, so a lab the training hospital never
    recorded cannot make a site look far away.
    """
    labs = [c for c in profiles.columns if source.get(c, 0) > 0]
    both = pd.concat([source[labs].to_frame("__source__").T, profiles[labs]])
    return profile_distance(both, eps)["__source__"].drop("__source__").rename("ordering_distance")
