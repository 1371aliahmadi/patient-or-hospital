"""Load eICU (full database or the open demo) into the project's standard tables.

Every data source is converted to the same two tables, so the rest of the code
never needs to know which database it is looking at:

stays   one row per ICU stay
        stay_id, site, los_hours, died, admit_clock_hour
labs    one row per lab test
        stay_id, lab, t_hours (hours since ICU admission)

`site` is the hospital. In eICU that is `hospitalid`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# eICU lab names -> the project's lab names. Point-of-care ("bedside") glucose is
# kept apart from lab glucose on purpose: who uses point-of-care testing, and how
# often, is itself an ordering habit.
EICU_LAB_MAP: dict[str, str] = {
    "lactate": "lactate",
    "creatinine": "creatinine",
    "potassium": "potassium",
    "sodium": "sodium",
    "glucose": "glucose",
    "bedside glucose": "glucose_poc",
    "WBC x 1000": "wbc",
    "platelets x 1000": "platelets",
    "Hgb": "hemoglobin",
    "total bilirubin": "bilirubin",
    "pH": "ph",
    "paO2": "pao2",
    "troponin - I": "troponin",
    "PT - INR": "inr",
    "magnesium": "magnesium",
}


def _clock_hour(hhmmss: pd.Series) -> pd.Series:
    """'13:14:00' -> 13.233 (hours after midnight)."""
    parts = hhmmss.astype(str).str.split(":", expand=True).astype(float)
    return parts[0] + parts[1] / 60 + parts[2] / 3600


def load_stays(root: str | Path) -> pd.DataFrame:
    """One row per ICU stay, from eICU's patient table."""
    p = pd.read_csv(
        Path(root) / "patient.csv.gz",
        usecols=[
            "patientunitstayid",
            "hospitalid",
            "unitdischargeoffset",
            "hospitaldischargestatus",
            "unitadmittime24",
        ],
    )
    return pd.DataFrame(
        {
            "stay_id": p["patientunitstayid"].astype("int64"),
            "site": p["hospitalid"].astype("int64"),
            "los_hours": p["unitdischargeoffset"] / 60.0,
            # NaN status (unknown outcome) stays NaN, not "alive".
            "died": p["hospitaldischargestatus"].map({"Expired": 1.0, "Alive": 0.0}),
            "admit_clock_hour": _clock_hour(p["unitadmittime24"]),
        }
    )


def load_labs(root: str | Path, lab_map: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per lab test, for the labs in `lab_map`.

    A test is counted once even if eICU stores a revised result for it, so
    rows with the same stay, lab and time are dropped as duplicates.
    """
    lab_map = EICU_LAB_MAP if lab_map is None else lab_map
    labs = pd.read_csv(
        Path(root) / "lab.csv.gz",
        usecols=["patientunitstayid", "labname", "labresultoffset"],
    )
    labs = labs[labs["labname"].isin(lab_map)]
    out = pd.DataFrame(
        {
            "stay_id": labs["patientunitstayid"].astype("int64"),
            "lab": labs["labname"].map(lab_map),
            "t_hours": labs["labresultoffset"] / 60.0,
        }
    )
    return out.drop_duplicates().reset_index(drop=True)


def load_sites(root: str | Path) -> pd.DataFrame:
    """Hospital descriptors (size, teaching status, region). Not used by the model."""
    h = pd.read_csv(Path(root) / "hospital.csv.gz")
    return h.rename(columns={"hospitalid": "site"})
