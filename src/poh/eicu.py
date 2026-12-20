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


BED_CATEGORIES = {"<100": 1, "100 - 249": 2, "250 - 499": 3, ">= 500": 4}


def hospital_covariates(root: str | Path, stay_ids) -> pd.DataFrame:
    """H4 adjustment covariates per hospital, over the given ICU stays (patientunitstayid).

    apache_pred_mortality: mean APACHE IV predicted hospital mortality (-1 in eICU means missing).
    median_age: '> 89' counts as 90. beds: size category 1-4 (<100 ... >=500).
    teaching: 1 for teaching hospitals. Missing values stay missing.
    """
    root = Path(root)
    ids = pd.Index(pd.Series(list(stay_ids)).astype("int64").unique())
    p = pd.read_csv(root / "patient.csv.gz", usecols=["patientunitstayid", "hospitalid", "age"])
    p = p[p["patientunitstayid"].isin(ids)]
    age = pd.to_numeric(p["age"].replace("> 89", "90"), errors="coerce")
    a = pd.read_csv(
        root / "apachePatientResult.csv.gz",
        usecols=["patientunitstayid", "apacheversion", "predictedhospitalmortality"],
    )
    a = a[(a["apacheversion"].astype(str) == "IV") & a["patientunitstayid"].isin(ids)]
    pred = pd.to_numeric(a["predictedhospitalmortality"], errors="coerce").where(lambda s: s >= 0)
    pred = pd.Series(pred.to_numpy(), index=a["patientunitstayid"].to_numpy())
    site_of = p.set_index("patientunitstayid")["hospitalid"]
    h = load_sites(root).set_index("site")
    out = pd.DataFrame(
        {
            "apache_pred_mortality": pred.groupby(site_of.reindex(pred.index).to_numpy()).mean(),
            "median_age": age.groupby(p["hospitalid"].to_numpy()).median(),
        }
    )
    out["beds"] = h["numbedscategory"].map(BED_CATEGORIES).reindex(out.index)
    out["teaching"] = h["teachingstatus"].map({True: 1.0, False: 0.0, "t": 1.0, "f": 0.0}).reindex(out.index)
    out.index.name = "site"
    return out


def deepehr_lab_map(mapping_csv: str | Path, labs) -> dict[str, str]:
    """eICU lab names -> DeepEHR event names, read from HarmoICU's Mapping_observation.csv.

    Uses the same mapping DeepEHR's own eICU build uses ('lab:<labname>' entries),
    so ordering profiles count the same tests that reach the model.
    """
    m = pd.read_csv(mapping_csv, encoding="utf-8-sig", dtype=str).fillna("")
    out: dict[str, str] = {}
    for name, ids in zip(m["UMLS_Name"], m["eICU_IDs"], strict=True):
        if name not in labs:
            continue
        for item in ids.split("|"):
            item = item.strip()
            if item.startswith("lab:"):
                out[item[len("lab:") :]] = name
    return out
