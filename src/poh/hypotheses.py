"""The confirmatory tests of docs/analysis_plan.md, written before the data exists.

Each function takes the aggregate tables the pipeline already writes and
returns one row of numbers: the estimate, the p-value and whether the plan's
support rule is met. Writing them now means the analysis can't drift towards
whatever looks best once results are in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

DISCRETIONARY = ("lactate", "ph", "pao2", "troponin", "bilirubin", "inr")
ROUTINE = ("creatinine", "potassium", "sodium", "glucose", "wbc", "platelets", "hemoglobin", "magnesium")
EPS_PER_DAY = 0.01  # added to P10 and P90 so a lab some hospitals never order still has a finite spread
METRIC = "mean_abs_delta_logit"  # analysis plan amendment 1: change in risk on the logit scale


def log_spread(profile: pd.DataFrame, eps: float = EPS_PER_DAY) -> pd.Series:
    """log((P90 + eps) / (P10 + eps)) across hospitals, per lab. `profile` is hospitals x labs (tests/day)."""
    return np.log((profile.quantile(0.90) + eps) / (profile.quantile(0.10) + eps))


def h1_discretionary_vs_routine(profile: pd.DataFrame, n_perm: int = 10_000, seed: int = 0) -> dict:
    """H1: hospitals disagree more on discretionary labs. One-sided permutation test on the median difference."""
    spread = log_spread(profile)
    disc = spread.reindex([lab for lab in DISCRETIONARY if lab in spread.index]).dropna()
    rout = spread.reindex([lab for lab in ROUTINE if lab in spread.index]).dropna()
    observed = disc.median() - rout.median()
    pooled = np.concatenate([disc.to_numpy(), rout.to_numpy()])
    rng = np.random.default_rng(seed)
    k = len(disc)
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(pooled)
        null[i] = np.median(perm[:k]) - np.median(perm[k:])
    p = (1 + np.sum(null >= observed)) / (1 + n_perm)
    return {
        "hypothesis": "H1",
        "estimate": float(observed),
        "estimate_meaning": "median log spread, discretionary minus routine",
        "p_value": float(p),
        "supported": bool(observed > 0 and p < 0.05),
        "n_discretionary": len(disc),
        "n_routine": len(rout),
    }


def _paired(
    summary: pd.DataFrame, metric: str = METRIC, kinds: tuple[str, str] = ("hospital", "control")
) -> pd.DataFrame:
    """One row per hospital: a scenario and its matched control (`kinds`), side by side."""
    s = summary[summary["kind"].isin(kinds)]
    wide = s.pivot_table(index="site", columns="kind", values=metric)
    dist = s.groupby("site")["ordering_distance"].first()
    return wide.assign(ordering_distance=dist).dropna(subset=list(kinds))


def h2_profile_vs_control(summary: pd.DataFrame, metric: str = METRIC) -> dict:
    """H2: risk moves more under a hospital's ordering profile than under its matched control.

    `summary` is results/stress/<run>/stress_summary.csv.
    """
    w = _paired(summary, metric)
    res = stats.wilcoxon(w["hospital"], w["control"], alternative="greater")
    ratio = float((w["hospital"] / w["control"].replace(0, np.nan)).median())
    p = float(res.pvalue)
    verdict = (
        "supported" if (p < 0.05 and ratio >= 1.5) else "small effect" if (p < 0.05 and ratio > 1) else "not supported"
    )
    return {
        "hypothesis": "H2",
        "estimate": ratio,
        "estimate_meaning": f"median ratio of {metric}, profile / matched control",
        "p_value": p,
        "supported": verdict == "supported",
        "verdict": verdict,
        "n_hospitals": len(w),
    }


def h2b_discretionary_vs_routine_labs(summary: pd.DataFrame, metric: str = METRIC) -> dict:
    """H2b: thinning only the discretionary labs moves risk more than thinning only the routine ones.

    Each is first divided by its own matched control (same expected number of events
    removed evenly from all labs), so the comparison is not about how many events go.
    `supported` uses the raw p-value; the paper judges it after Holm correction.
    """
    d = _paired(summary, metric, ("disc", "discctrl"))
    r = _paired(summary, metric, ("rout", "routctrl"))
    both = pd.concat(
        {"r_d": d["disc"] / d["discctrl"].replace(0, np.nan), "r_r": r["rout"] / r["routctrl"].replace(0, np.nan)},
        axis=1,
    ).dropna()
    res = stats.wilcoxon(both["r_d"], both["r_r"], alternative="greater")
    return {
        "hypothesis": "H2b",
        "estimate": float((both["r_d"] / both["r_r"]).median()),
        "estimate_meaning": "median of r_D / r_R (each scenario over its matched control)",
        "p_value": float(res.pvalue),
        "supported": bool(res.pvalue < 0.05),
        "n_hospitals": len(both),
    }


def h3_dose_response(summary: pd.DataFrame, metric: str = METRIC) -> dict:
    """H3: hospitals further from MIMIC-IV's ordering move risk more (one-sided Spearman)."""
    w = _paired(summary, metric)
    rho, p = stats.spearmanr(w["ordering_distance"], w["hospital"], alternative="greater")
    return {
        "hypothesis": "H3",
        "estimate": float(rho),
        "estimate_meaning": f"Spearman rho, ordering distance vs {metric}",
        "p_value": float(p),
        "supported": bool(rho > 0 and p < 0.05),
        "n_hospitals": len(w),
    }


def h4_meta_regression(transfer: pd.DataFrame, covariates: tuple[str, ...] = ()) -> dict:
    """H4: per-hospital AUROC against ordering distance, inverse-variance weighted.

    `transfer` has one row per hospital: auroc, auroc_se, ordering_distance and the covariates.
    Weighted least squares with weights 1/se^2; the test is on the distance coefficient (two-sided
    p reported, support needs a negative coefficient).
    """
    d = transfer.dropna(subset=["auroc", "auroc_se", "ordering_distance", *covariates])
    X = np.column_stack([np.ones(len(d)), d["ordering_distance"], *[d[c] for c in covariates]]).astype(float)
    y = d["auroc"].to_numpy(float)
    w = 1 / d["auroc_se"].to_numpy(float) ** 2
    XtW = X.T * w
    cov = np.linalg.inv(XtW @ X)
    beta = cov @ XtW @ y
    resid = y - X @ beta
    dof = len(d) - X.shape[1]
    scale = float((w * resid**2).sum() / dof) if dof > 0 else np.nan
    se = np.sqrt(np.diag(cov) * max(scale, 1.0))  # never claim less uncertainty than the bootstrap SEs give
    t = beta[1] / se[1]
    p = float(2 * stats.t.sf(abs(t), dof)) if dof > 0 else np.nan
    return {
        "hypothesis": "H4",
        "estimate": float(beta[1]),
        "estimate_meaning": "change in AUROC per unit of ordering distance",
        "std_error": float(se[1]),
        "p_value": p,
        "supported": bool(beta[1] < 0 and p < 0.05),
        "n_hospitals": len(d),
    }


def h5_budget_breaches(flagged_share: pd.Series, budget: float = 0.10, tolerance: float = 0.20) -> dict:
    """H5: share of hospitals whose flagged share exceeds the budget by more than `tolerance` (relative)."""
    over = flagged_share > budget * (1 + tolerance)
    share = float(over.mean())
    return {
        "hypothesis": "H5",
        "estimate": share,
        "estimate_meaning": f"share of hospitals flagging more than {budget * (1 + tolerance):.0%} of stays",
        "p_value": np.nan,
        "supported": bool(share >= 0.25),
        "n_hospitals": int(over.size),
    }


def holm(p_values: pd.Series) -> pd.Series:
    """Holm-adjusted p-values (for the secondary hypotheses together)."""
    p = p_values.dropna().sort_values()
    m = len(p)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(p.to_numpy())])
    return pd.Series(np.minimum(adj, 1.0), index=p.index).reindex(p_values.index)
