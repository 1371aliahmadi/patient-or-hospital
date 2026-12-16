"""Teaching demo: alarm budgets on synthetic ICU risk scores.

Everything here is SIMULATED (poh.alarms.simulate_scores); no patient data.
It answers two questions and writes two figures:

1. How many deteriorating patients can we catch for a given nurse budget
   (alarms per patient-day), and does a snooze after each alarm help?
2. A threshold tuned at the home hospital: does it keep the budget at hospitals
   whose ordering habits push scores up? What does the robust threshold cost?
   And how well does each hospital do if it re-sets the threshold from its own
   scores (no outcome labels needed)?

Run:  python scripts/alarms_demo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from poh.alarms import (  # noqa: E402
    alarms_per_patient_day,
    optimise_threshold_snooze,
    robust_threshold,
    sensitivity,
    simulate_scores,
    threshold_for_budget,
)

# Default validated chart palette (light surface)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# Scenario name -> constant added to the risk logit (stand-in for ordering habits)
# Weak early-warning signal, so the budget actually binds
SIGNAL = 0.5

SCENARIOS = {"Home hospital": 0.0, "Orders less": -0.3, "Orders more": 0.3, "Orders much more": 0.6}


POLICIES = (("Home threshold", BLUE), ("Robust threshold", ORANGE), ("Local, label-free", AQUA))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/alarms_synthetic"))
    ap.add_argument("--n-stays", type=int, default=2000)
    ap.add_argument("--budget", type=float, default=2.0, help="alarms per patient-day for part 2")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    scores, events = simulate_scores(n_stays=args.n_stays, signal=SIGNAL, seed=0)
    print(f"Simulated {args.n_stays} stays, {events.notna().sum()} with an event, {len(scores) / 24:.0f} patient-days")

    # Part 1: sensitivity vs budget, for each snooze
    budgets = [0.25, 0.5, 1, 1.5, 2, 3, 4]
    rows = []
    for b in budgets:
        best, table = optimise_threshold_snooze(scores, events, b)
        rows.append(table.assign(budget=b, best=table["snooze"] == best.snooze))
    curve = pd.concat(rows, ignore_index=True)
    curve.to_csv(args.out / "sensitivity_vs_budget.csv", index=False)
    print("\nBest policy per budget:")
    print(
        curve[curve.best][["budget", "snooze", "tau", "sensitivity", "median_lead_hours"]]
        .round(3)
        .to_string(index=False)
    )

    fig, ax = plt.subplots(figsize=(6.4, 4))
    style(ax)
    for s, color in zip((0, 2, 8), (BLUE, ORANGE, AQUA), strict=True):
        d = curve[curve.snooze == s]
        ax.plot(d.budget, d.sensitivity, color=color, linewidth=2, marker="o", markersize=5, label=f"snooze {s} h")
        ax.annotate(
            f"snooze {s} h",
            (d.budget.iloc[-1], d.sensitivity.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
        )
    ax.set_xlabel("Nurse budget (alarms per patient-day)", color=INK)
    ax.set_ylabel("Share of events caught 0-12 h ahead", color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 5)
    ax.set_title(
        "More budget catches more patients; snoozing spends it better", color=INK, fontsize=11, loc="left", pad=12
    )
    ax.text(
        0,
        -0.2,
        "Simulated data (poh.alarms.simulate_scores), 2,000 stays.",
        transform=ax.transAxes,
        color=INK2,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(args.out / "fig_a1_sensitivity_vs_budget.png", dpi=200)
    plt.close(fig)

    # Part 2: same patients, different ordering habits
    best, _ = optimise_threshold_snooze(scores, events, args.budget)
    snooze = best.snooze
    scen = {
        name: simulate_scores(n_stays=args.n_stays, signal=SIGNAL, seed=0, shift=sh) for name, sh in SCENARIOS.items()
    }
    tau_home = threshold_for_budget(scen["Home hospital"][0], args.budget, snooze)
    tau_rob, per = robust_threshold({k: v[0] for k, v in scen.items()}, args.budget, snooze)
    out = []
    for name, (sc, ev) in scen.items():
        tau_local = threshold_for_budget(sc, args.budget, snooze)  # this hospital's own scores, no labels
        for label, tau in (
            ("Home threshold", tau_home),
            ("Robust threshold", tau_rob),
            ("Local, label-free", tau_local),
        ):
            sens, lead = sensitivity(sc, ev, tau, snooze)
            out.append(
                {
                    "scenario": name,
                    "policy": label,
                    "tau": tau,
                    "alarms_per_patient_day": alarms_per_patient_day(sc, tau, snooze),
                    "sensitivity": sens,
                    "median_lead_hours": lead,
                }
            )
    res = pd.DataFrame(out)
    res.to_csv(args.out / "robust_threshold.csv", index=False)
    print(f"\nBudget {args.budget}/patient-day, snooze {snooze:g} h. Per-scenario thresholds:")
    print(per.round(3).to_string())
    print(res.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    names = list(SCENARIOS)
    x = range(len(names))
    w = 0.27
    for ax, col, ylab in zip(
        axes,
        ("alarms_per_patient_day", "sensitivity"),
        ("Alarms per patient-day", "Share of events caught"),
        strict=True,
    ):
        style(ax)
        for i, (label, color) in enumerate(POLICIES):
            d = res[res.policy == label].set_index("scenario").loc[names, col]
            ax.bar([j + (i - 1) * w for j in x], d.values, width=w - 0.03, color=color, label=label)
        ax.set_xticks(list(x), [n.replace(" ", "\n", 1) for n in names], color=INK, fontsize=8)
        ax.set_ylabel(ylab, color=INK)
    axes[0].axhline(args.budget, color=INK, linewidth=1, linestyle="--")
    axes[0].text(len(names) - 0.5, args.budget, " budget", va="bottom", ha="right", color=INK, fontsize=8)
    axes[1].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylim(0, 3.4)
    fig.suptitle(
        "A threshold tuned at home breaks the budget where ordering pushes scores up",
        color=INK,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.text(
        0.01, 0.01, "Simulated data. Ordering habits modelled as a shift in the risk logit.", color=INK2, fontsize=8
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(args.out / "fig_a2_robust_threshold.png", dpi=200)
    plt.close(fig)
    print(f"\nWrote figures and CSVs to {args.out}")


if __name__ == "__main__":
    main()
