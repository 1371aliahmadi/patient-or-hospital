"""Where each lab's events come from, and which ones are copies of the same result.

MIMIC-IV records nearly every lab result twice: in labevents, and as a copy
charted by the nurse in chartevents (data check, 20 Dec 2026: 99.4-99.6% of
chart rows for most plan labs). HarmoICU keeps both rows, and some labs (paO2,
troponin T) exist only as chart rows. A copy has the same stay, lab and value
as a lab-table row, at nearly the same time.

ev columns: stay_id, lab, t_hours, value, source, source_id
(source is the upper-case table name: LABEVENTS or LAB for the lab table;
CHARTEVENTS, NURSECHARTING, ... for the others).
"""

from __future__ import annotations

import pandas as pd

from poh.profiles import tests_in_window

LAB_TABLES = {"LABEVENTS", "LAB"}
COPY_TOLERANCE_HOURS = 1.0
VALUE_DECIMALS = 2


def mark_copies(ev: pd.DataFrame, tolerance_hours: float = COPY_TOLERANCE_HOURS, decimals: int = VALUE_DECIMALS):
    """True for rows outside the lab table that copy a lab-table row: same stay, lab and value within the tolerance."""
    e = ev[["stay_id", "lab", "t_hours", "source"]].assign(_v=ev["value"].round(decimals))
    e = e[e["_v"].notna()]
    is_copy = pd.Series(False, index=ev.index)
    in_lab = e["source"].isin(LAB_TABLES)
    other = e.loc[~in_lab].drop(columns="source").sort_values("t_hours")
    lab = e.loc[in_lab].drop(columns="source").rename(columns={"t_hours": "t_lab"}).sort_values("t_lab")
    if other.empty or lab.empty:
        return is_copy
    m = pd.merge_asof(
        other,
        lab,
        left_on="t_hours",
        right_on="t_lab",
        by=["stay_id", "lab", "_v"],
        tolerance=tolerance_hours,
        direction="nearest",
    )
    is_copy.loc[other.index[m["t_lab"].notna().to_numpy()]] = True
    return is_copy


def distinct_results(ev: pd.DataFrame, tolerance_hours: float = COPY_TOLERANCE_HOURS) -> pd.DataFrame:
    """One row per lab result: copies of lab-table rows dropped, then rows with the same stay, lab and time merged."""
    keep = ev[~mark_copies(ev, tolerance_hours)]
    return keep.drop_duplicates(subset=["stay_id", "lab", "t_hours"]).reset_index(drop=True)


def lab_sources(ev: pd.DataFrame, stays: pd.DataFrame, window_hours: float = 48) -> pd.DataFrame:
    """One row per lab: events by table, share of other-table rows that are copies, tests per patient-day.

    Rates are counted three ways: lab-table rows only, all rows, and distinct
    results (as `distinct_results`).
    """
    t = tests_in_window(ev, stays, window_hours).reset_index(drop=True)
    days = stays["los_hours"].clip(lower=0, upper=window_hours).sum() / 24.0
    t["copy"] = mark_copies(t)
    n_distinct = distinct_results(t).groupby("lab").size()
    rows = []
    for lab, g in t.groupby("lab"):
        is_lab = g["source"].isin(LAB_TABLES)
        n_other = int((~is_lab).sum())
        n_copy = int(g["copy"].sum())
        top = g.groupby(["source_id", "source"]).size().sort_values(ascending=False).head(4)
        rows.append(
            {
                "lab": lab,
                "events_lab_table": int(is_lab.sum()),
                "events_other_tables": n_other,
                "other_copy_share": round(n_copy / n_other, 3) if n_other else None,
                "per_day_lab_table_only": round(is_lab.sum() / days, 3),
                "per_day_all_rows": round(len(g) / days, 3),
                "per_day_distinct": round(int(n_distinct.get(lab, 0)) / days, 3),
                "top_source_ids": "; ".join(f"{i} {s} {n}" for (i, s), n in top.items()),
            }
        )
    return pd.DataFrame(rows).set_index("lab")
