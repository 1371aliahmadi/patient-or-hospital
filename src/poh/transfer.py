"""Per-hospital performance and alarm statistics for the real-transfer analysis (H4, H5).

Input is one row per stay: site, y (0/1 outcome), p (predicted risk).
Everything returned is aggregated per hospital.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from poh.deepehr_run import mortality_labels


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney form, ties counted half). NaN if one class is missing."""
    y = np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def hospital_metrics(stays: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Per hospital: stays, deaths, AUROC with bootstrap SE and 95% CI, calibration-in-the-large.

    Bootstrap resamples stays within the hospital with replacement; resamples
    with only one outcome class are skipped. Calibration-in-the-large is the
    observed death rate minus the mean predicted risk (positive: model underpredicts).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for site, g in stays.groupby("site", sort=True):
        y, p = g["y"].to_numpy(int), g["p"].to_numpy(float)
        a = auroc(y, p)
        boots = []
        if np.isfinite(a):
            for _ in range(n_boot):
                i = rng.integers(0, len(y), len(y))
                b = auroc(y[i], p[i])
                if np.isfinite(b):
                    boots.append(b)
        boots = np.asarray(boots)
        rows.append(
            {
                "site": site,
                "n_stays": len(y),
                "n_deaths": int(y.sum()),
                "auroc": a,
                "auroc_se": float(boots.std(ddof=1)) if len(boots) > 1 else np.nan,
                "auroc_ci_low": float(np.quantile(boots, 0.025)) if len(boots) else np.nan,
                "auroc_ci_high": float(np.quantile(boots, 0.975)) if len(boots) else np.nan,
                "observed_mortality": float(y.mean()),
                "mean_predicted": float(p.mean()),
                "calibration_in_the_large": float(y.mean() - p.mean()),
            }
        )
    return pd.DataFrame(rows).set_index("site")


def eligible_sites(metrics: pd.DataFrame, min_stays: int = 100, min_deaths: int = 10) -> pd.Index:
    """Analysis plan H4 sample: hospitals with at least `min_stays` stays and `min_deaths` deaths."""
    keep = (metrics["n_stays"] >= min_stays) & (metrics["n_deaths"] >= min_deaths)
    return metrics.index[keep]


def home_threshold(p_home: pd.Series, budget: float = 0.10) -> float:
    """Risk threshold that flags `budget` of the home (MIMIC-IV TEST) stays."""
    return float(np.quantile(p_home, 1 - budget))


def alarm_table(stays: pd.DataFrame, threshold: float, budget: float = 0.10) -> pd.DataFrame:
    """Per hospital: flagged share and sensitivity under the home threshold and a label-free local one.

    The local threshold is set from the hospital's own scores so that `budget`
    of its stays are flagged; it needs no outcomes.
    """
    rows = []
    for site, g in stays.groupby("site", sort=True):
        y, p = g["y"].to_numpy(bool), g["p"].to_numpy(float)
        local = float(np.quantile(p, 1 - budget))
        rows.append(
            {
                "site": site,
                "flagged_share_home": float((p >= threshold).mean()),
                "sensitivity_home": float((p[y] >= threshold).mean()) if y.any() else np.nan,
                "threshold_local": local,
                "flagged_share_local": float((p >= local).mean()),
                "sensitivity_local": float((p[y] >= local).mean()) if y.any() else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("site")


def stays_with_scores(dataset, stage1_db, p: pd.Series) -> pd.DataFrame:
    """One row per scored, labelled stay: SAMPLE_ID -> source stay -> hospital, outcome, risk."""
    reg = pd.read_csv(dataset / "train_test.csv", encoding="utf-8-sig")
    meta = pd.read_csv(stage1_db / "Audit" / "cohort_metadata_NOT_INPUT.csv", low_memory=False)
    meta = meta[["STAY", "HOSPITAL_ID", "ICUSTAY_ID"]].rename(columns={"STAY": "SOURCE_STAY"})
    y = mortality_labels(dataset).rename("y")
    t = reg[["SAMPLE_ID", "SOURCE_STAY"]].merge(meta, on="SOURCE_STAY", how="inner", validate="one_to_one")
    t = t.join(y, on="SAMPLE_ID", how="inner").join(p.rename("p"), on="SAMPLE_ID", how="inner")
    return t.rename(columns={"HOSPITAL_ID": "site"})
