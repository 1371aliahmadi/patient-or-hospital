"""The stress-test scenarios, built once and shared by every model that is stress-tested.

DeepEHR (scripts/stress/run_stress.py) and the baselines (scripts/baselines/run_baseline.py)
must see the same hospitals, ratios and matched controls, and the same random removals.
`build_scenarios` gives the first; `replay_test_events` gives the second by thinning the
packaged events shard by shard in the same order and with the same seed as
`deepehr_run.make_scenario_dataset`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from poh.harmo import lab_event_ids, load_eicu_orders, load_stage1
from poh.profiles import distance_to_source, ordering_profile
from poh.stress import (
    DISCRETIONARY_LABS,
    ROUTINE_LABS,
    delta_logit,
    matched_uniform_ratios,
    rate_ratios,
    removal_ratios,
    shift_events,
)


@dataclass
class ScenarioSet:
    chosen: list
    dist: pd.Series
    src: pd.Series
    hosp: pd.DataFrame
    names: list[str]
    id_of: dict[str, int]
    m_count: pd.Series
    scenarios: list[tuple[str, object, dict[int, float]]]  # (kind, site, EVENT_ID -> ratio)


def build_scenarios(
    mrun: Path,
    erun: Path,
    eicu_raw: Path,
    mapping_csv: Path,
    n_hospitals: int = 20,
    min_stays: int = 100,
    replay: str = "removal",
    groups: bool = True,
) -> ScenarioSet:
    """Hospitals, ordering profiles and scenarios as in the analysis plan (H2, H2b, H3)."""
    m_stays, m_labs = load_stage1(mrun / "Stage1data" / "MIMIC4", site_name="MIMIC-IV")
    e_stays, e_labs = load_eicu_orders(erun / "Stage1data" / "eICU", eicu_raw, mapping_csv)
    names = sorted(set(m_labs["lab"]) | set(e_labs["lab"]))
    src = ordering_profile(m_labs, m_stays, names, min_stays=1).iloc[0]
    hosp = ordering_profile(e_labs, e_stays, names, min_stays=min_stays)
    counts = e_stays["site"].value_counts()
    chosen = [s for s in counts.index if s in hosp.index][:n_hospitals]
    dist = distance_to_source(src, hosp.loc[chosen])

    types = pd.read_csv(mrun / "dataset" / "INPUT" / "event_types.csv", encoding="utf-8-sig")
    id_of = {v: k for k, v in lab_event_ids(types, set(names)).items()}
    m_count = m_labs["lab"].value_counts()

    make_ratios = removal_ratios if replay == "removal" else rate_ratios
    lab_groups = {"disc": DISCRETIONARY_LABS, "rout": ROUTINE_LABS} if groups else {}
    plan_labs = [n for n in (*DISCRETIONARY_LABS, *ROUTINE_LABS) if n in names]

    def as_ids(r: pd.Series) -> dict[int, float]:
        return {id_of[n]: float(v) for n, v in r.items() if n in id_of}

    scenarios = []
    for site in chosen:
        r = make_ratios(hosp.loc[site], src)
        scenarios += [("hospital", site, as_ids(r)), ("control", site, as_ids(matched_uniform_ratios(r, m_count)))]
        for g, labs in lab_groups.items():
            rg = r.reindex([n for n in labs if n in r.index])
            if rg.empty:
                continue
            ctrl = matched_uniform_ratios(rg, m_count, labs=[n for n in plan_labs if n in r.index])
            scenarios += [(g, site, as_ids(rg)), (f"{g}ctrl", site, as_ids(ctrl))]
    return ScenarioSet(chosen, dist, src, hosp, names, id_of, m_count, scenarios)


def load_test_shards(dataset: Path, test_ids: set[int]) -> list[pd.DataFrame]:
    """The TEST stays' events, one frame per shard, in the order make_scenario_dataset reads them."""
    out = []
    for shard in sorted((dataset / "INPUT" / "events").glob("*.parquet")):
        ev = pq.read_table(shard).to_pandas()
        ev = ev[ev["SAMPLE_ID"].isin(test_ids)]
        if not ev.empty:
            out.append(ev)
    return out


def replay_test_events(shards: list[pd.DataFrame], ratio_by_event: dict[int, float] | None, seed: int):
    """The same events make_scenario_dataset writes for this scenario and seed, as one frame."""
    rng = np.random.default_rng(seed)
    if hasattr(ratio_by_event, "apply"):  # stay-dependent ratios (poh.extra_scenarios.BandedRatios)
        parts = [ratio_by_event.apply(ev, rng) for ev in shards]
    else:
        parts = [shift_events(ev, ratio_by_event, rng) if ratio_by_event else ev for ev in shards]
    return pd.concat(parts, ignore_index=True)


def summarise(kind: str, site, d: float, ps: list[pd.Series], p0: pd.Series, labels: pd.Series, threshold: float):
    """One stress_summary.csv row: mean |delta logit| etc. over stays, averaged over seeds."""
    common = p0.index
    for p in ps:
        common = common.intersection(p.index)
    P = np.column_stack([p.loc[common].to_numpy() for p in ps])  # stays x seeds
    base = p0.loc[common].to_numpy()[:, None]
    dl, dr = delta_logit(P, base), P - base
    y = labels.loc[common]
    auc = float(np.mean([roc_auc_score(y, P[:, k]) for k in range(P.shape[1])])) if y.nunique() == 2 else np.nan
    return {
        "scenario": f"{kind}_{site}" if site != "" else kind,
        "kind": kind,
        "site": site,
        "ordering_distance": d,
        "seeds": P.shape[1],
        "auroc": auc,
        "mean_abs_delta_logit": float(np.abs(dl).mean(axis=1).mean()),
        "mean_delta_logit": float(dl.mean()),
        "mean_abs_delta_risk": float(np.abs(dr).mean(axis=1).mean()),
        "mean_delta_risk": float(dr.mean()),
        "alarm_rate": float((P >= threshold).mean()),
        "n": len(common),
    }
