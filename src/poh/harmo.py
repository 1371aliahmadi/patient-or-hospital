"""Read HarmoICU outputs (DeepEHR's data pipeline) into the project's standard tables.

Using HarmoICU's harmonised event names means MIMIC-IV and eICU are compared in
one vocabulary: 'Lactate' in eICU is the same NAME as 'Lactate' in MIMIC-IV.

stays   stay_id, site, los_hours, died
labs    stay_id, lab, t_hours

For eICU the site is the hospital (HOSPITAL_ID). MIMIC-IV is one hospital, so
its site is the constant 'MIMIC-IV'.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Source tables whose events are ordered lab tests (not monitor or nurse charting).
LAB_TABLES = {"lab", "LABEVENTS"}


def load_stage1(stage1_db_dir: str | Path, site_name: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stays and lab events from one database's HarmoICU Stage1 folder."""
    d = Path(stage1_db_dir)
    meta = pd.read_csv(d / "Audit" / "cohort_metadata_NOT_INPUT.csv", low_memory=False)
    died = meta.get("IN_HOSPITAL_MORTALITY", meta.get("IN_ICU_MORTALITY"))
    site = meta["HOSPITAL_ID"] if "HOSPITAL_ID" in meta and site_name is None else (site_name or d.name)
    stays = pd.DataFrame(
        {
            "stay_id": meta["STAY"].astype(str),
            "site": site,
            "los_hours": pd.to_numeric(meta["LOS_HOURS"], errors="coerce"),
            "died": pd.to_numeric(died, errors="coerce"),
        }
    )
    obs = pd.read_parquet(d / "Input" / "observations.parquet", columns=["STAY", "HOURS", "NAME", "SOURCE_TABLE"])
    obs = obs[obs["SOURCE_TABLE"].isin(LAB_TABLES)]
    labs = pd.DataFrame(
        {"stay_id": obs["STAY"].astype(str), "lab": obs["NAME"], "t_hours": obs["HOURS"].astype(float)}
    ).drop_duplicates()
    return stays, labs.reset_index(drop=True)


def lab_event_ids(event_types: pd.DataFrame, lab_names: set[str]) -> dict[int, str]:
    """EVENT_ID -> NAME for observation events that are lab tests."""
    obs = event_types[(event_types["TYPE"] == "OBS") & event_types["NAME"].isin(lab_names)]
    return dict(zip(obs["EVENT_ID"].astype(int), obs["NAME"], strict=True))
