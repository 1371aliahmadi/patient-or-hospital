"""Alarm budgets: the most deteriorating patients caught within what nurses can handle.

The setting. A model gives every ICU patient a risk score every hour. Whenever
the score crosses a threshold `tau`, an alarm fires; after an alarm, that
patient's alarms are snoozed for `snooze` hours. Nurses can absorb at most
`budget` alarms per patient-day. Among settings that respect the budget, we
want the one that catches the most patients before their event.

The optimisation problem:

    maximise   sensitivity(tau, snooze)
    subject to alarms_per_patient_day(tau, snooze) <= budget

Three facts make it easy to solve exactly:

1. For a fixed snooze, the alarm count can only go down as tau goes up, so the
   smallest tau meeting the budget is found by bisection.
2. Sensitivity can only go down as tau goes up, so that smallest feasible tau is
   also the best one for that snooze.
3. Snooze takes few sensible values (0, 1, 2, 4, 8 h), so we try each.

Fact 1 needs no labels: alarm counts come from scores alone. That is what lets
a new hospital set its threshold to its nurses' budget on day one, before any
outcomes are known (`threshold_for_budget`). Sensitivity needs labels, so the
snooze choice is made on labelled development data (`optimise_threshold_snooze`).

Under ordering shift, the same patients produce different scores. The robust
choice (`robust_threshold`) takes the threshold that meets the budget in every
plausible scenario, which is simply the largest of the per-scenario thresholds.

Data layout (long format, one row per patient-hour):
    scores: stay_id, hour, score
    events: stay_id -> onset hour (NaN or missing if the patient never has the event)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def alarm_hours(scores: pd.DataFrame, tau: float, snooze: float) -> pd.DataFrame:
    """Rows of `scores` at which an alarm fires (score >= tau, not snoozed)."""
    above = scores[scores["score"] >= tau].sort_values(["stay_id", "hour"])
    if snooze <= 0 or above.empty:
        return above
    keep = np.zeros(len(above), dtype=bool)
    stay = above["stay_id"].to_numpy()
    hour = above["hour"].to_numpy(dtype=float)
    last_stay, last_alarm = None, -np.inf
    for i in range(len(above)):
        if stay[i] != last_stay:
            last_stay, last_alarm = stay[i], -np.inf
        if hour[i] >= last_alarm + snooze:
            keep[i] = True
            last_alarm = hour[i]
    return above[keep]


def alarms_per_patient_day(scores: pd.DataFrame, tau: float, snooze: float) -> float:
    patient_days = len(scores) / 24.0  # one row per patient-hour
    return len(alarm_hours(scores, tau, snooze)) / patient_days


def sensitivity(
    scores: pd.DataFrame,
    events: pd.Series,
    tau: float,
    snooze: float,
    min_lead: float = 0.0,
    max_lead: float = 12.0,
) -> tuple[float, float]:
    """Share of event stays alarmed between max_lead and min_lead hours before onset,
    and the median lead time (hours) of the first such alarm."""
    onset = events.dropna()
    if onset.empty:
        return float("nan"), float("nan")
    a = alarm_hours(scores[scores["stay_id"].isin(onset.index)], tau, snooze)
    a = a.assign(onset=a["stay_id"].map(onset))
    lead = a["onset"] - a["hour"]
    hit = a[(lead >= min_lead) & (lead <= max_lead)]
    first = (hit["onset"] - hit["hour"]).groupby(hit["stay_id"]).max()
    return len(first) / len(onset), float(first.median()) if len(first) else float("nan")


def threshold_for_budget(scores: pd.DataFrame, budget: float, snooze: float, iters: int = 40) -> float:
    """Smallest threshold whose alarm rate is within `budget` alarms per patient-day.

    Uses scores only (no labels), by bisection on the monotone alarm count.
    """
    lo, hi = float(scores["score"].min()), float(scores["score"].max()) + 1e-9
    if alarms_per_patient_day(scores, lo, snooze) <= budget:
        return lo
    for _ in range(iters):
        mid = (lo + hi) / 2
        if alarms_per_patient_day(scores, mid, snooze) <= budget:
            hi = mid
        else:
            lo = mid
    return hi


@dataclass
class AlarmPolicy:
    tau: float
    snooze: float
    sensitivity: float
    median_lead_hours: float
    alarms_per_patient_day: float


def optimise_threshold_snooze(
    scores: pd.DataFrame,
    events: pd.Series,
    budget: float,
    snoozes: tuple[float, ...] = (0, 1, 2, 4, 8),
    **lead_window,
) -> tuple[AlarmPolicy, pd.DataFrame]:
    """Best (threshold, snooze) under the budget on labelled data, plus every option tried."""
    rows = []
    for s in snoozes:
        tau = threshold_for_budget(scores, budget, s)
        sens, lead = sensitivity(scores, events, tau, s, **lead_window)
        rows.append(AlarmPolicy(tau, s, sens, lead, alarms_per_patient_day(scores, tau, s)))
    table = pd.DataFrame([r.__dict__ for r in rows])
    best = max(rows, key=lambda r: (r.sensitivity, -r.snooze))
    return best, table


def robust_threshold(scenarios: dict[str, pd.DataFrame], budget: float, snooze: float) -> tuple[float, pd.Series]:
    """Threshold that keeps alarms within budget in every scenario.

    Each scenario is the same patients scored under a different ordering habit.
    Alarm counts fall as tau rises, so the threshold that works everywhere is the
    largest per-scenario threshold. Also returns the per-scenario thresholds.
    """
    per = pd.Series({k: threshold_for_budget(v, budget, snooze) for k, v in scenarios.items()})
    return float(per.max()), per


def simulate_scores(
    n_stays: int = 2000,
    hours: int = 48,
    prevalence: float = 0.1,
    signal: float = 1.5,
    shift: float = 0.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Synthetic hourly risk scores for teaching and tests.

    Each stay has a baseline risk level plus noise. Event stays drift upward
    over the 12 hours before onset (strength `signal`). `shift` adds a constant
    to every score, a stand-in for a hospital whose ordering habits inflate risk.
    """
    rng = np.random.default_rng(seed)
    stay = np.repeat(np.arange(n_stays), hours)
    hour = np.tile(np.arange(hours, dtype=float), n_stays)
    base = np.repeat(rng.normal(0, 1, n_stays), hours)
    has_event = rng.random(n_stays) < prevalence
    onset = np.where(has_event, rng.uniform(14, hours, n_stays), np.nan)
    to_onset = np.repeat(onset, hours) - hour
    ramp = np.where((to_onset >= 0) & (to_onset <= 12), signal * (1 - to_onset / 12) * 2, 0.0)
    logit = -3 + 0.8 * base + ramp + rng.normal(0, 0.5, len(stay)) + shift
    scores = pd.DataFrame({"stay_id": stay, "hour": hour, "score": 1 / (1 + np.exp(-logit))})
    scores = scores[~(np.repeat(onset, hours) < hour)]  # nothing recorded after the event
    return scores.reset_index(drop=True), pd.Series(onset, index=np.arange(n_stays))
