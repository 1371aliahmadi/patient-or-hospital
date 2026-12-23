"""Exploratory scenarios added on 23 Dec 2026 (docs/deviations.md, "Limitations work").

1. Per-lab removal: one plan lab at a time, removed fully (one deterministic run) or thinned
   to half (seeds 0 and 1). Measures how much each lab moves a model's predictions.
2. Severity-banded replay: a hospital's ordering rates differ by how sick the patient is.
   eICU rates are taken within tertiles of APACHE IV predicted hospital mortality and applied
   to MIMIC-IV stays within tertiles of SOFA (first 24 h, from ricu). The matched control
   removes the same expected number of results per band, evenly over the labs.

Both reuse the registered machinery (poh.scenarios, poh.stress); nothing registered changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from poh.harmo import load_eicu_orders, load_stage1
from poh.profiles import ordering_profile
from poh.stress import DISCRETIONARY_LABS, ROUTINE_LABS, matched_uniform_ratios, removal_ratios, shift_events

PER_LAB_LEVELS = ((0.0, (0,)), (0.5, (0, 1)))  # (keep ratio, seeds)
N_BANDS = 3


def slug(lab: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", lab.lower())[:16]


def per_lab_scenarios(id_of: dict[str, int], names) -> list[tuple[str, str, dict[int, float], tuple[int, ...]]]:
    """(kind, lab, EVENT_ID -> ratio, seeds) for every plan lab present."""
    plan = [n for n in (*DISCRETIONARY_LABS, *ROUTINE_LABS) if n in names and n in id_of]
    out = []
    for lab in plan:
        for keep, seeds in PER_LAB_LEVELS:
            out.append((f"lab{int(keep * 100):02d}", slug(lab), {id_of[lab]: keep}, seeds))
    return out


@dataclass
class BandedRatios:
    """Stay-dependent ratios: each stay's band picks its EVENT_ID -> ratio map.

    Stays without a band use `default`. `apply` thins one event table like `shift_events`.
    """

    band_of: pd.Series  # SAMPLE_ID -> band (0..N_BANDS-1)
    by_band: dict[int, dict[int, float]]
    default: dict[int, float]

    def apply(self, events: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        band = events["SAMPLE_ID"].map(self.band_of)
        parts = []
        for b in [*sorted(self.by_band), None]:
            sel = band.isna() if b is None else band.eq(b)
            if not sel.any():
                continue
            ratio = self.default if b is None else self.by_band[b]
            parts.append(shift_events(events[sel], ratio, rng) if ratio else events[sel])
        out = pd.concat(parts, ignore_index=True)
        return out.sort_values(["SAMPLE_ID", "HOURS", "EVENT_ID"], kind="mergesort").reset_index(drop=True)


def tertile_bands(x: pd.Series, reference: pd.Series | None = None) -> pd.Series:
    """Band 0, 1, 2 by tertile cut-points of `reference` (default: x itself); NaN stays NaN."""
    ref = (x if reference is None else reference).dropna()
    cuts = np.quantile(ref, [1 / 3, 2 / 3])
    b = pd.Series(np.digitize(x, cuts), index=x.index).astype(float)
    return b.where(x.notna())


def eicu_apache_pred(raw_root: str | Path) -> pd.Series:
    """APACHE IV predicted hospital mortality per eICU stay ("eICU_<id>"); -1 means missing."""
    a = pd.read_csv(
        Path(raw_root) / "apachePatientResult.csv.gz",
        usecols=["patientunitstayid", "apacheversion", "predictedhospitalmortality"],
    )
    a = a[a["apacheversion"].astype(str) == "IV"]
    pred = pd.to_numeric(a["predictedhospitalmortality"], errors="coerce").where(lambda s: s >= 0)
    return pd.Series(pred.to_numpy(), index="eICU_" + a["patientunitstayid"].astype(str)).groupby(level=0).first()


def severity_scenarios(
    mrun: Path,
    erun: Path,
    eicu_raw: Path,
    mapping_csv: Path,
    sofa_csv: Path,
    chosen,
    names,
    id_of: dict[str, int],
    test_reg: pd.DataFrame,
) -> tuple[list[tuple[str, object, BandedRatios]], pd.DataFrame]:
    """Banded hospital and control scenarios for the chosen hospitals, and a table of band sizes.

    sofa_csv: stay_id (MIMIC-IV icustay id), sofa (max over hours 0-23), written by
    scripts/limitations/ricu_sofa.R. test_reg: train_test.csv rows of the TEST stays.
    """
    m_stays, m_labs = load_stage1(mrun / "Stage1data" / "MIMIC4", site_name="MIMIC-IV")
    e_stays, e_labs = load_eicu_orders(erun / "Stage1data" / "eICU", eicu_raw, mapping_csv)

    sofa = pd.read_csv(sofa_csv)
    sofa = pd.Series(sofa["sofa"].to_numpy(float), index="MIMIC4_" + sofa["stay_id"].astype(str))
    test_stays = test_reg["SOURCE_STAY"].astype(str)
    m_band = tertile_bands(sofa.reindex(m_stays["stay_id"]).set_axis(m_stays["stay_id"]), sofa.reindex(test_stays))
    apache = eicu_apache_pred(eicu_raw)
    e_band = tertile_bands(apache.reindex(e_stays["stay_id"]).set_axis(e_stays["stay_id"]), apache)

    def as_ids(r: pd.Series) -> dict[int, float]:
        return {id_of[n]: float(v) for n, v in r.items() if n in id_of}

    # MIMIC-IV rate and result count per band (all MIMIC-IV stays with a band).
    mb = m_stays.assign(site=m_stays["stay_id"].map(m_band))
    mb = mb[mb["site"].notna()]
    src_b = ordering_profile(m_labs, mb, names, min_stays=1)
    cnt_b = m_labs.assign(band=m_labs["stay_id"].map(m_band)).groupby(["band", "lab"]).size().unstack(fill_value=0)
    src_all = ordering_profile(m_labs, m_stays, names, min_stays=1).iloc[0]
    m_count = m_labs["lab"].value_counts()

    band_of = test_reg.set_index("SAMPLE_ID")["SOURCE_STAY"].astype(str).map(m_band)
    band_of = band_of[band_of.notna()]
    sizes = []
    scenarios = []
    for site in chosen:
        es = e_stays[e_stays["site"] == site]
        eb = es.assign(site=es["stay_id"].map(e_band))
        eb = eb[eb["site"].notna()]
        hosp_b = ordering_profile(e_labs, eb, names, min_stays=1)
        hosp_all = ordering_profile(e_labs, es, names, min_stays=1).iloc[0]
        r_all = removal_ratios(hosp_all, src_all)
        by_h, by_c = {}, {}
        for b in range(N_BANDS):
            if float(b) not in hosp_b.index or float(b) not in src_b.index:
                r = r_all  # a band this hospital has no profile for keeps the hospital's overall ratios
            else:
                r = removal_ratios(hosp_b.loc[float(b)], src_b.loc[float(b)])
            w = cnt_b.loc[float(b)] if float(b) in cnt_b.index else m_count
            by_h[b], by_c[b] = as_ids(r), as_ids(matched_uniform_ratios(r, w))
            sizes.append({"site": site, "band": b, "eicu_stays": int((eb["site"] == b).sum())})
        default_h = as_ids(r_all)
        default_c = as_ids(matched_uniform_ratios(r_all, m_count))
        scenarios += [
            ("sevhospital", site, BandedRatios(band_of, by_h, default_h)),
            ("sevcontrol", site, BandedRatios(band_of, by_c, default_c)),
        ]
    test_band_sizes = band_of.value_counts().sort_index()
    for b, n in test_band_sizes.items():
        sizes.append({"site": "MIMIC-IV TEST", "band": int(b), "eicu_stays": np.nan, "mimic_test_stays": int(n)})
    return scenarios, pd.DataFrame(sizes)
