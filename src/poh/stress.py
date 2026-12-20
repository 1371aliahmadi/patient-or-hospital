"""Ordering stress test: replay a patient's record as if another hospital had ordered the labs.

The patient's physiology is kept. Only *how often each lab was measured* changes,
following the ratio between the target hospital's and the source hospital's
ordering rate for that lab (tests per patient-day):

* ratio < 1, thinning: each measurement is kept with probability = ratio.
  Kept values are untouched.
* ratio > 1, densifying: extra measurements are added at random times within the
  stay's observed window. Their values are linearly interpolated from the
  patient's own measurements of that lab (held flat before the first and after
  the last), so they add no new information about the patient.
* A lab the patient never had stays absent: its values cannot be invented.

If a model's risk moves a lot under these replays, it is reading the hospital's
ordering habits rather than the patient. `matched_uniform_ratios` builds the
control: the same expected number of lab events, changed equally for every lab,
which separates "which tests a hospital orders" from "how much data there is".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The analysis plan's lab groups, in HarmoICU's names (the names DeepEHR's events use).
# INR has no event in DeepEHR's vocabulary, so it cannot be replayed; troponin I and T
# both count as troponin. H1 (eICU profiles) still uses all 15 labs.
DISCRETIONARY_LABS = ("Lactate", "pH", "Arterial Partial Pressure of Oxygen", "Troponin I", "Troponin T", "Bilirubin")
ROUTINE_LABS = (
    "Creatinine",
    "Potassium",
    "Sodium",
    "Glucose",
    "White Blood Cells (Count)",
    "Platelets",
    "Hemoglobin",
    "Magnesium",
)
PLAN_LABS = DISCRETIONARY_LABS + ROUTINE_LABS  # the labs the replay may change (analysis plan, section 2)


def rate_ratios(target: pd.Series, source: pd.Series, floor: float = 0.01, cap: float = 10.0) -> pd.Series:
    """Per-lab ratio target_rate / source_rate, over labs the source orders.

    Labs the source never orders are dropped (nothing to thin or densify).
    `floor` keeps a near-zero target from deleting every measurement because of
    a tiny sample; `cap` limits densifying.
    """
    source = source[source > 0]
    target = target.reindex(source.index).fillna(0.0)
    return (target / source).clip(lower=floor, upper=cap)


def removal_ratios(target: pd.Series, source: pd.Series, floor: float = 0.01) -> pd.Series:
    """Removal-only ratios (analysis plan H2): min(target/source, 1) per lab.

    A lab the target hospital orders less often is thinned to its rate; a lab it
    orders more often stays as recorded. Only real results are deleted, so no
    value is ever invented.
    """
    return rate_ratios(target, source, floor=floor, cap=1.0)


def matched_uniform_ratios(ratios: pd.Series, source_counts: pd.Series, labs=None) -> pd.Series:
    """One ratio for every lab, giving the same expected total number of lab events.

    `labs` is the set the control spreads over (default: the labs in `ratios`).
    Labs in `labs` but not in `ratios` count as unchanged (ratio 1) in the scenario,
    so a scenario that thins only the discretionary labs gets a control that removes
    the same expected number of events evenly from all labs.
    """
    labs = ratios.index if labs is None else pd.Index(labs)
    w = source_counts.reindex(labs).fillna(0)
    r = ratios.reindex(labs).fillna(1.0)
    total = float((r * w).sum() / w.sum()) if w.sum() > 0 else 1.0
    return pd.Series(total, index=labs)


def delta_logit(p, p0, eps: float = 1e-6):
    """logit(p) - logit(p0), with probabilities clipped to [eps, 1 - eps].

    On the logit scale a stay at 2% risk and one at 50% can move by the same
    amount; on the probability scale the first barely can.
    """
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    p0 = np.clip(np.asarray(p0, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p)) - np.log(p0 / (1 - p0))


def result_groups(events: pd.DataFrame, tolerance_hours: float = 1.0, decimals: int = 2) -> pd.Series:
    """Group id per row: a lab result and its copy share a group.

    DeepEHR's input has no source table, but MIMIC-IV carries nearly every lab
    result twice (labevents and a chartevents copy, same value, nearly the same
    time). Thinning must remove a result with its copy, or the copy survives.
    Rows of one stay and event type with the same value, each within
    `tolerance_hours` of the previous one, form a chain; a chain is cut into
    consecutive pairs, so no group holds more than two rows. Two separate
    results with the same value within the tolerance may be paired; each group
    is still kept with probability r, so the expected share kept is unchanged.
    """
    v = events["VALUE"].astype(float).round(decimals)
    order = np.lexsort(
        (events["HOURS"].to_numpy(float), v.to_numpy(), events["EVENT_ID"].to_numpy(), events["SAMPLE_ID"].to_numpy())
    )
    s = events.iloc[order]
    sv = v.iloc[order].to_numpy()
    same_key = (
        (s["SAMPLE_ID"].to_numpy()[1:] == s["SAMPLE_ID"].to_numpy()[:-1])
        & (s["EVENT_ID"].to_numpy()[1:] == s["EVENT_ID"].to_numpy()[:-1])
        & (sv[1:] == sv[:-1])
        & (np.diff(s["HOURS"].to_numpy(float)) <= tolerance_hours)
    )
    chain = np.concatenate([[0], np.cumsum(~same_key)])
    starts = np.flatnonzero(np.concatenate([[True], ~same_key]))
    pos_in_chain = np.arange(len(chain)) - starts[chain]
    pair = np.concatenate([[True], (pos_in_chain[1:] % 2 == 0)])  # True where a new pair starts
    gid_sorted = np.cumsum(pair) - 1
    gid = np.empty(len(events), dtype=np.int64)
    gid[order] = gid_sorted
    return pd.Series(gid, index=events.index)


def shift_events(
    events: pd.DataFrame,
    ratio_by_event: dict[int, float],
    rng: np.random.Generator,
    window_hours: float = 48.0,
) -> pd.DataFrame:
    """Apply per-event-type ratios to a long event table.

    events: SAMPLE_ID, HOURS, EVENT_ID, VALUE (HarmoICU/DeepEHR layout).
    ratio_by_event: EVENT_ID -> ratio. Event types not listed are left alone.
    Thinning keeps each lab result with probability min(ratio, 1), together with
    its copies (`result_groups`). Returns a new table sorted by SAMPLE_ID, HOURS, EVENT_ID.
    """
    ev = events.reset_index(drop=True)
    eid = ev["EVENT_ID"].astype(int)
    ratio = eid.map(ratio_by_event)
    touched = ratio.notna()

    # Thinning: one draw per result, shared by its copies.
    keep = pd.Series(True, index=ev.index)
    if touched.any():
        t = ev[touched]
        gid = result_groups(t)
        u = rng.random(int(gid.max()) + 1)[gid.to_numpy()]
        keep[touched] = u < ratio[touched].clip(upper=1.0).to_numpy()
    out = [ev[keep]]

    # Densifying (exploratory): add Poisson((ratio - 1) * n) interpolated results per stay and lab,
    # n counting each result once.
    dense = ev[touched & (ratio > 1)]
    if len(dense):
        dense = dense.loc[~result_groups(dense).duplicated()]
        span_end = ev.groupby("SAMPLE_ID")["HOURS"].max().clip(upper=window_hours)
        extra = []
        for (sid, e), g in dense.groupby(["SAMPLE_ID", "EVENT_ID"], sort=False):
            n_new = rng.poisson((ratio_by_event[int(e)] - 1.0) * len(g))
            if n_new == 0:
                continue
            t = np.sort(rng.uniform(0.0, max(float(span_end[sid]), 1e-3), n_new))
            g = g.sort_values("HOURS")
            vals = g["VALUE"].to_numpy(dtype=float)
            ok = np.isfinite(vals)
            v = np.interp(t, g["HOURS"].to_numpy()[ok], vals[ok]) if ok.any() else np.full(n_new, np.nan)
            extra.append(pd.DataFrame({"SAMPLE_ID": sid, "HOURS": t, "EVENT_ID": e, "VALUE": v}))
        if extra:
            out.append(pd.concat(extra, ignore_index=True).astype(ev.dtypes.to_dict()))
    shifted = pd.concat(out, ignore_index=True)
    return shifted.sort_values(["SAMPLE_ID", "HOURS", "EVENT_ID"], kind="mergesort").reset_index(drop=True)
