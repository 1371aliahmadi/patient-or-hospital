"""Paper figures and the confirmatory hypothesis table, from aggregate results.

    python scripts/paper/make_figures.py --template          # simulated inputs, to see the layout now
    python scripts/paper/make_figures.py --stress results/stress/mimic4/stress_summary.csv \
        --transfer results/transfer/transfer.csv --alarms results/alarms/alarm_policies.csv

Inputs (aggregate only, one row per hospital or scenario):
    stress_summary.csv written by scripts/stress/run_stress.py
    transfer.csv       site, dataset (eICU | Zigong), auroc, auroc_lo, auroc_hi, auroc_se, ordering_distance, n, deaths
    alarm_policies.csv site, policy (Home threshold | Local, label-free | Robust threshold), flagged_share, sensitivity

With --template every figure carries a "TEMPLATE: simulated numbers" stamp and
goes to results/paper_template/, so it can never be mistaken for a result.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from poh import hypotheses as hyp  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
POLICY_COLORS = {"Home threshold": BLUE, "Robust threshold": ORANGE, "Local, label-free": AQUA}


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def finish(fig, path: Path, title: str, note: str, template: bool):
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.01, note, color=INK2, fontsize=7.5)
    if template:
        fig.text(0.99, 0.01, "TEMPLATE: simulated numbers", color=ORANGE, fontsize=9, ha="right", weight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- simulated inputs
def simulate_inputs(n: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    dist = rng.uniform(0.2, 2.0, n)
    ctrl = rng.uniform(0.006, 0.015, n)
    prof = ctrl * (1 + 0.8 * dist) + rng.normal(0, 0.002, n)
    rows = [
        {
            "scenario": "original",
            "kind": "original",
            "site": "",
            "ordering_distance": np.nan,
            "mean_abs_delta_logit": 0.0,
            "alarm_rate": 0.10,
        }
    ]
    for i in range(n):
        site = str(100 + i)
        rows += [
            {
                "scenario": f"hospital_{site}",
                "kind": "hospital",
                "site": site,
                "ordering_distance": dist[i],
                "mean_abs_delta_logit": prof[i],
                "alarm_rate": 0.10 + 0.04 * (dist[i] - 1) + rng.normal(0, 0.01),
            },
            {
                "scenario": f"control_{site}",
                "kind": "control",
                "site": site,
                "ordering_distance": dist[i],
                "mean_abs_delta_logit": ctrl[i],
                "alarm_rate": 0.10 + rng.normal(0, 0.01),
            },
        ]
    stress = pd.DataFrame(rows)
    se = rng.uniform(0.015, 0.05, n)
    auroc = 0.84 - 0.04 * dist + rng.normal(0, se)
    transfer = pd.DataFrame(
        {
            "site": [str(100 + i) for i in range(n)],
            "dataset": "eICU",
            "auroc": auroc,
            "auroc_se": se,
            "ordering_distance": dist,
        }
    )
    transfer.loc[len(transfer)] = {
        "site": "Zigong",
        "dataset": "Zigong",
        "auroc": 0.72,
        "auroc_se": 0.04,
        "ordering_distance": 2.3,
    }
    transfer["auroc_lo"] = transfer["auroc"] - 1.96 * transfer["auroc_se"]
    transfer["auroc_hi"] = transfer["auroc"] + 1.96 * transfer["auroc_se"]
    home = 0.10 * np.exp(0.35 * (dist - 1) + rng.normal(0, 0.1, n))
    alarms = pd.concat(
        [
            pd.DataFrame(
                {
                    "site": transfer.site[:n],
                    "policy": "Home threshold",
                    "flagged_share": home,
                    "sensitivity": np.clip(0.45 + 0.8 * (home - 0.1), 0, 1),
                }
            ),
            pd.DataFrame(
                {
                    "site": transfer.site[:n],
                    "policy": "Robust threshold",
                    "flagged_share": home * 0.7,
                    "sensitivity": np.clip(0.38 + 0.8 * (home * 0.7 - 0.1), 0, 1),
                }
            ),
            pd.DataFrame(
                {
                    "site": transfer.site[:n],
                    "policy": "Local, label-free",
                    "flagged_share": 0.10,
                    "sensitivity": 0.45 + rng.normal(0, 0.03, n),
                }
            ),
        ],
        ignore_index=True,
    )
    return stress, transfer, alarms


# ---------------------------------------------------------------- figures
def fig_stress(stress: pd.DataFrame, out: Path, template: bool):
    w = hyp._paired(stress).sort_values("ordering_distance")
    fig, ax = plt.subplots(figsize=(6.4, max(3.5, 0.16 * len(w) + 1.5)))
    style(ax, grid="x")
    y = np.arange(len(w))
    ax.hlines(y, w["control"], w["hospital"], color=GRID, linewidth=2)
    ax.scatter(w["control"], y, s=30, color=BLUE, label="Matched control (same number of tests)", zorder=3)
    ax.scatter(w["hospital"], y, s=30, color=ORANGE, label="Hospital's ordering habits", zorder=3)
    ax.set_yticks(y, w.index, fontsize=6.5)
    ax.set_ylabel("eICU hospital (closest to MIMIC-IV ordering at the bottom)", color=INK, fontsize=8)
    ax.set_xlabel("Mean |change in predicted risk| (log-odds)", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    r = hyp.h2_profile_vs_control(stress)
    finish(
        fig,
        out / "fig2_stress_profile_vs_control.png",
        "Same patients, other hospitals' ordering habits: how far does predicted risk move?",
        f"H2: median ratio {r['estimate']:.2f}, Wilcoxon p = {r['p_value']:.2g}, {r['n_hospitals']} hospitals.",
        template,
    )


def fig_dose(stress: pd.DataFrame, out: Path, template: bool):
    w = hyp._paired(stress)
    fig, ax = plt.subplots(figsize=(5.6, 4))
    style(ax, grid="both")
    ax.scatter(w["ordering_distance"], w["hospital"], s=36, color=ORANGE, edgecolor="white", linewidth=1)
    ax.set_xlabel("Ordering distance from MIMIC-IV (mean |log rate difference|)", color=INK, fontsize=9)
    ax.set_ylabel("Mean |change in predicted risk| (log-odds)", color=INK, fontsize=9)
    ax.set_ylim(bottom=0)
    r = hyp.h3_dose_response(stress)
    finish(
        fig,
        out / "fig3_dose_response.png",
        "The more a hospital orders differently, the more risk moves?",
        f"H3: Spearman rho = {r['estimate']:.2f}, one-sided p = {r['p_value']:.2g}.",
        template,
    )


def fig_transfer(transfer: pd.DataFrame, out: Path, template: bool):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    style(ax, grid="both")
    for ds, color in (("eICU", BLUE), ("Zigong", ORANGE)):
        d = transfer[transfer["dataset"] == ds][["ordering_distance", "auroc", "auroc_lo", "auroc_hi"]].astype(float)
        ax.errorbar(
            d["ordering_distance"].to_numpy(),
            d["auroc"].to_numpy(),
            yerr=np.vstack([d["auroc"] - d["auroc_lo"], d["auroc_hi"] - d["auroc"]]),
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1,
            alpha=0.9,
            markersize=5,
            markeredgecolor="white",
            label=f"{ds} hospital" if ds == "eICU" else "Zigong (China)",
        )
    ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("Ordering distance from MIMIC-IV", color=INK, fontsize=9)
    ax.set_ylabel("Mortality AUROC (95% CI)", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    r = hyp.h4_meta_regression(transfer[transfer["dataset"] == "eICU"])
    finish(
        fig,
        out / "fig4_real_transfer.png",
        "Does real performance drop where ordering differs most?",
        f"H4 (unadjusted here): slope {r['estimate']:.3f} AUROC per unit distance, p = {r['p_value']:.2g}.",
        template,
    )


def fig_alarms(alarms: pd.DataFrame, out: Path, template: bool, budget: float = 0.10):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, col, lab in zip(
        axes, ("flagged_share", "sensitivity"), ("Share of stays flagged", "Sensitivity"), strict=True
    ):
        style(ax)
        for i, (pol, color) in enumerate(POLICY_COLORS.items()):
            v = alarms.loc[alarms["policy"] == pol, col].to_numpy()
            x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(v))
            ax.scatter(x, v, s=14, color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
            ax.hlines(np.median(v), i - 0.28, i + 0.28, color=INK, linewidth=1.5)
        ax.set_xticks(range(3), [p.replace(", ", ",\n").replace(" t", "\nt") for p in POLICY_COLORS], fontsize=8)
        ax.set_ylabel(lab, color=INK, fontsize=9)
    axes[0].axhline(budget, color=INK, linestyle="--", linewidth=1)
    axes[0].axhspan(budget, budget * 1.2, color=GRID, alpha=0.6, linewidth=0)
    axes[0].text(2.45, budget * 1.2, "budget +20%", fontsize=7, color=INK2, ha="right", va="bottom")
    home = alarms.loc[alarms["policy"] == "Home threshold", "flagged_share"]
    r = hyp.h5_budget_breaches(home, budget=budget)
    finish(
        fig,
        out / "fig5_alarm_policies.png",
        "Alarm budget per eICU hospital under three threshold policies",
        f"H5: {r['estimate']:.0%} of hospitals exceed the budget by >20% with the MIMIC-IV threshold. Line = median.",
        template,
    )


def hypothesis_table(stress, transfer, alarms) -> pd.DataFrame:
    rows = [
        hyp.h2_profile_vs_control(stress),
        hyp.h3_dose_response(stress),
        hyp.h4_meta_regression(transfer[transfer["dataset"] == "eICU"]),
        hyp.h5_budget_breaches(alarms.loc[alarms["policy"] == "Home threshold", "flagged_share"]),
    ]
    t = pd.DataFrame(rows).set_index("hypothesis")
    secondary = [h for h in ("H3", "H4", "H5") if h in t.index]
    t["p_holm"] = np.nan
    t.loc[secondary, "p_holm"] = hyp.holm(t.loc[secondary, "p_value"])
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", action="store_true", help="use simulated inputs (layout preview)")
    ap.add_argument("--stress", type=Path)
    ap.add_argument("--transfer", type=Path)
    ap.add_argument("--alarms", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.template:
        stress, transfer, alarms = simulate_inputs()
        out = args.out or Path("results/paper_template")
    else:
        if not (args.stress and args.transfer and args.alarms):
            ap.error("give --stress, --transfer and --alarms, or --template")
        stress, transfer, alarms = (
            pd.read_csv(p, dtype={"site": str}) for p in (args.stress, args.transfer, args.alarms)
        )
        out = args.out or Path("results/paper")
    out.mkdir(parents=True, exist_ok=True)
    fig_stress(stress, out, args.template)
    fig_dose(stress, out, args.template)
    fig_transfer(transfer, out, args.template)
    fig_alarms(alarms, out, args.template)
    table = hypothesis_table(stress, transfer, alarms)
    table.to_csv(out / "hypotheses.csv")
    print(table[["estimate", "p_value", "p_holm", "supported"]].round(4).to_string())
    print(f"Wrote figures and hypotheses.csv to {out}")


if __name__ == "__main__":
    main()
