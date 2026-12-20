"""Where each lab's events come from, and which ones are copies of the same result.

MIMIC-IV records many lab results twice: in labevents, and as a copy charted by
the nurse in chartevents. HarmoICU keeps both rows. A copy has the same stay, lab
and value as a labevents row, a little earlier or later.

ev columns: stay_id, lab, t_hours, value, source, source_id
(source is the upper-case table name: LABEVENTS, CHARTEVENTS, LAB, ...).
"""

from __future__ import annotations

import pandas as pd

from poh.profiles import tests_in_window


def mark_copies(ev: pd.DataFrame, tolerance_hours: float = 1.0, decimals: int = 2) -> pd.Series:
    """True for CHARTEVENTS rows that copy a LABEVENTS row: same stay, lab and value within the tolerance."""
    e = ev[["stay_id", "lab", "t_hours", "source"]].assign(_v=ev["value"].round(decimals))
    e = e[e["_v"].notna()]
    is_copy = pd.Series(False, index=ev.index)
    chart = e.loc[e["source"] == "CHARTEVENTS"].drop(columns="source").sort_values("t_hours")
    lab = e.loc[e["source"] == "LABEVENTS"].drop(columns="source").rename(columns={"t_hours": "t_lab"})
    lab = lab.sort_values("t_lab")
    if chart.empty or lab.empty:
        return is_copy
    m = pd.merge_asof(
        chart,
        lab,
        left_on="t_hours",
        right_on="t_lab",
        by=["stay_id", "lab", "_v"],
        tolerance=tolerance_hours,
        direction="nearest",
    )
    is_copy.loc[chart.index[m["t_lab"].notna().to_numpy()]] = True
    return is_copy


def lab_sources(ev: pd.DataFrame, stays: pd.DataFrame, window_hours: float = 48) -> pd.DataFrame:
    """One row per lab: events by source, share of chart rows that are copies, tests per patient-day.

    Rates are counted three ways: labevents (or eICU lab) rows only, all rows,
    and distinct results (all rows minus chart copies).
    """
    t = tests_in_window(ev, stays, window_hours).reset_index(drop=True)
    days = stays["los_hours"].clip(lower=0, upper=window_hours).sum() / 24.0
    t["copy"] = mark_copies(t)
    rows = []
    for lab, g in t.groupby("lab"):
        is_lab = g["source"].isin({"LABEVENTS", "LAB"})
        n_chart = int((g["source"] == "CHARTEVENTS").sum())
        n_copy = int(g["copy"].sum())
        top = g.groupby(["source_id", "source"]).size().sort_values(ascending=False).head(4)
        rows.append(
            {
                "lab": lab,
                "events_lab_table": int(is_lab.sum()),
                "events_chartevents": n_chart,
                "chart_copy_share": round(n_copy / n_chart, 3) if n_chart else None,
                "per_day_lab_table_only": round(is_lab.sum() / days, 3),
                "per_day_all_rows": round(len(g) / days, 3),
                "per_day_distinct": round((len(g) - n_copy) / days, 3),
                "top_source_ids": "; ".join(f"{i} {s} {n}" for (i, s), n in top.items()),
            }
        )
    return pd.DataFrame(rows).set_index("lab")
