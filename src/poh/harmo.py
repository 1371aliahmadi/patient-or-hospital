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

from poh import eicu  # noqa: E402
from poh.labsources import distinct_results  # noqa: E402
from poh.stress import PLAN_LABS  # noqa: E402


def load_stage1_stays(stage1_db_dir: str | Path, site_name: str | None = None) -> pd.DataFrame:
    """Stays of one database's HarmoICU Stage1 cohort: stay_id, site, los_hours, died."""
    d = Path(stage1_db_dir)
    meta = pd.read_csv(d / "Audit" / "cohort_metadata_NOT_INPUT.csv", low_memory=False)
    died = meta.get("IN_HOSPITAL_MORTALITY", meta.get("IN_ICU_MORTALITY"))
    site = meta["HOSPITAL_ID"] if "HOSPITAL_ID" in meta and site_name is None else (site_name or d.name)
    return pd.DataFrame(
        {
            "stay_id": meta["STAY"].astype(str),
            "site": site,
            "los_hours": pd.to_numeric(meta["LOS_HOURS"], errors="coerce"),
            "died": pd.to_numeric(died, errors="coerce"),
        }
    )


def load_stage1(
    stage1_db_dir: str | Path, site_name: str | None = None, labs: tuple[str, ...] = PLAN_LABS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stays and lab results from one database's HarmoICU Stage1 folder.

    Only the analysis plan's labs are read, from every source table, and each
    result is counted once: MIMIC-IV copies nearly every lab result into
    chartevents, and paO2 and troponin T exist only there (data check, 20 Dec 2026).
    """
    d = Path(stage1_db_dir)
    obs = pd.read_parquet(
        d / "Input" / "observations.parquet",
        columns=["STAY", "HOURS", "NAME", "VALUE", "SOURCE_TABLE"],
        filters=[("NAME", "in", list(labs))],
    )
    ev = pd.DataFrame(
        {
            "stay_id": obs["STAY"].astype(str),
            "lab": obs["NAME"],
            "t_hours": obs["HOURS"].astype(float),
            "value": pd.to_numeric(obs["VALUE"], errors="coerce"),
            "source": obs["SOURCE_TABLE"].astype(str).str.upper(),
        }
    )
    return load_stage1_stays(d, site_name), distinct_results(ev)[["stay_id", "lab", "t_hours"]]


def load_eicu_orders(
    stage1_db_dir: str | Path, raw_root: str | Path, mapping_csv: str | Path, labs: tuple[str, ...] = PLAN_LABS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """eICU stays from the HarmoICU cohort, lab tests from eICU's raw lab table.

    Ordering habits are measured on every test that was done, whether or not
    HarmoICU could read its value: HarmoICU drops all eICU paO2 results because
    eICU writes the unit 'mm Hg' (data check, 20 Dec 2026). Tests at the same
    stay, lab and time count once (as in eicu.load_labs).
    """
    stays = load_stage1_stays(stage1_db_dir)
    raw = eicu.load_labs(raw_root, eicu.deepehr_lab_map(mapping_csv, labs))
    labs_df = raw.assign(stay_id="eICU_" + raw["stay_id"].astype(str))
    return stays, labs_df[["stay_id", "lab", "t_hours"]]


def lab_event_ids(event_types: pd.DataFrame, lab_names: set[str]) -> dict[int, str]:
    """EVENT_ID -> NAME for observation events that are lab tests."""
    obs = event_types[(event_types["TYPE"] == "OBS") & event_types["NAME"].isin(lab_names)]
    return dict(zip(obs["EVENT_ID"].astype(int), obs["NAME"], strict=True))
