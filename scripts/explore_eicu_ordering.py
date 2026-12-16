"""Step 1: how differently do eICU hospitals order lab tests?

Runs on the open eICU demo or the full eICU database, with the same code:

    python scripts/explore_eicu_ordering.py --dataset eicu_demo
    python scripts/explore_eicu_ordering.py --dataset eicu --out results/eicu_full

Writes only aggregate tables and figures (per hospital, at least --min-stays
stays each), never patient rows, so the outputs are safe to commit and share.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from poh import eicu
from poh.config import get_paths
from poh.profiles import (
    clock_profile,
    ordering_profile,
    outcome_gap,
    share_of_stays_tested,
    tests_in_window,
    variation_across_sites,
)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
TEXT = "#191919"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#f0f0f0", "#f5a77e", "#c4501a"])

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": TEXT,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def bootstrap_rate_ratio(labs, stays, lab, window_hours, n_boot=500, seed=0):
    """Died/survived tests-per-day ratio with a 95% interval, resampling stays."""
    s = stays[stays["died"].notna()].copy()
    s["obs_days"] = s["los_hours"].clip(0, window_hours) / 24
    s = s[s["obs_days"] > 0]
    t = tests_in_window(labs[labs["lab"] == lab], s, window_hours)
    s["n"] = s["stay_id"].map(t.groupby("stay_id").size()).fillna(0)
    died = s[s["died"] == 1][["n", "obs_days"]].to_numpy()
    alive = s[s["died"] == 0][["n", "obs_days"]].to_numpy()

    def ratio(d, a):
        return (d[:, 0].sum() / d[:, 1].sum()) / (a[:, 0].sum() / a[:, 1].sum())

    rng = np.random.default_rng(seed)
    boots = [
        ratio(died[rng.integers(0, len(died), len(died))], alive[rng.integers(0, len(alive), len(alive))])
        for _ in range(n_boot)
    ]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return ratio(died, alive), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset", choices=["eicu_demo", "eicu"], default="eicu_demo", help="which eICU under POH_DATA_ROOT"
    )
    ap.add_argument("--eicu-root", help="override the folder (default: from POH_DATA_ROOT)")
    ap.add_argument("--out", help="default results/<dataset>")
    ap.add_argument("--min-stays", type=int, default=15)
    ap.add_argument("--window-hours", type=float, default=48)
    args = ap.parse_args()
    args.eicu_root = args.eicu_root or str(get_paths().dataset(args.dataset))
    out = Path(args.out or f"results/{args.dataset}")
    out.mkdir(parents=True, exist_ok=True)
    W, M = args.window_hours, args.min_stays

    stays = eicu.load_stays(args.eicu_root)
    labs = eicu.load_labs(args.eicu_root)
    sites = eicu.load_sites(args.eicu_root)
    lab_names = sorted(set(eicu.EICU_LAB_MAP.values()))

    profile = ordering_profile(labs, stays, lab_names, W, M)
    tested = share_of_stays_tested(labs, stays, lab_names, W, M)
    var = variation_across_sites(profile)
    clock = clock_profile(labs, stays, W, M)

    kept = stays[stays["site"].isin(profile.index)]
    summary = {
        "hospitals_total": stays["site"].nunique(),
        "stays_total": len(stays),
        "hospitals_kept": len(profile),
        "stays_kept": len(kept),
        "min_stays": M,
        "deaths_kept": int(kept["died"].sum()),
    }
    pd.Series(summary).to_csv(out / "summary.csv", header=["value"])
    profile.round(3).to_csv(out / "ordering_profile_per_day.csv")
    tested.round(3).to_csv(out / "share_of_stays_tested.csv")
    var.round(3).to_csv(out / "variation_across_hospitals.csv")

    # Outcome gap for every lab, pooled over kept hospitals, with bootstrap CIs.
    gaps = pd.DataFrame(
        [(lab, *bootstrap_rate_ratio(labs, kept, lab, W)) for lab in lab_names],
        columns=["lab", "rate_ratio", "ci_low", "ci_high"],
    ).set_index("lab")
    gaps.round(3).to_csv(out / "died_vs_survived_rate_ratio.csv")
    outcome_gap(labs, stays, "lactate", W, M).round(3).to_csv(out / "lactate_gap_per_hospital.csv")

    # Morning-batch share: tests resulted 07:00-11:59, per hospital. eICU stores
    # when the result was available, so a 04:00-06:00 blood draw shows up here.
    MORNING = [7, 8, 9, 10, 11]
    morning = clock[MORNING].sum(axis=1).rename("share_07_to_12")
    morning.round(3).to_csv(out / "morning_share_per_hospital.csv")

    # Teaching vs non-teaching hospitals: is the habit linked to hospital type?
    by_type = profile.join(sites.set_index("site")["teachingstatus"]).groupby("teachingstatus").median()
    by_type.round(3).to_csv(out / "profile_by_teaching_status.csv")

    # ---------- Figure 1: the ordering heatmap ----------
    order_labs = var.index.tolist()
    rel = np.log2((profile[order_labs] + 0.05) / (profile[order_labs].median() + 0.05)).clip(-2, 2)
    rel = rel.loc[rel.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(7.2, max(4, 0.13 * len(rel) + 1.5)))
    im = ax.imshow(rel.to_numpy(), aspect="auto", cmap=DIVERGING, vmin=-2, vmax=2, interpolation="nearest")
    ax.set_xticks(range(len(order_labs)), order_labs, rotation=45, ha="right")
    ax.set_yticks([])
    ax.set_ylabel(f"{len(rel)} hospitals (sorted by overall ordering intensity)")
    ax.set_title(
        "How often each hospital orders each test, relative to the typical hospital\n"
        "(first 48 h of ICU stay; labs sorted from most to least variable)",
        loc="left",
        color=TEXT,
        fontsize=10,
    )
    cb = fig.colorbar(im, ax=ax, ticks=[-2, -1, 0, 1, 2], fraction=0.04, pad=0.02)
    cb.ax.set_yticklabels(["¼×", "½×", "typical", "2×", "≥4×"])
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig1_ordering_heatmap.png", dpi=180)
    plt.close(fig)

    # ---------- Figure 2: which labs vary most ----------
    fig, ax = plt.subplots(figsize=(6, 4))
    v = var.sort_values("cv")
    ax.barh(v.index, v["cv"], color=BLUE, height=0.6)
    for y, (cv, r) in enumerate(zip(v["cv"], v["p90_p10_ratio"], strict=False)):
        label = f"{cv:.2f}" + (f"   (P90/P10 = {r:.1f}×)" if np.isfinite(r) else "")
        ax.text(cv + 0.01, y, label, va="center", color=TEXT, fontsize=8)
    ax.set_xlabel("Coefficient of variation of tests per patient-day across hospitals")
    ax.set_xlim(0, v["cv"].max() * 1.6)
    ax.set_title("Which tests do hospitals disagree on most?", loc="left", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig2_variation_by_lab.png", dpi=180)
    plt.close(fig)

    # ---------- Figure 3: clock time ----------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [2, 1]})
    pooled = clock.mean()
    a1.bar(pooled.index, pooled.values, color=BLUE, width=0.8)
    a1.axvspan(6.5, 11.5, color=ORANGE, alpha=0.12, lw=0)
    a1.text(9, pooled.max() * 1.02, "07:00–11:59", ha="center", color=TEXT, fontsize=8)
    a1.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    a1.set_ylabel("Share of tests")
    a1.set_title("When do lab results arrive? (average hospital)", loc="left", color=TEXT, fontsize=10)
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(morning))
    a2.scatter(jitter, morning.values, s=22, color=BLUE, edgecolor="white", linewidth=1)
    a2.axhline(len(MORNING) / 24, color=GRAY, lw=1, ls="--")
    a2.text(0.58, len(MORNING) / 24 - 0.015, "if spread evenly", va="top", ha="right", color=GRAY, fontsize=8)
    a2.set_xlim(-0.5, 0.6)
    a2.set_xticks([])
    a2.set_ylabel("Share of a hospital's results at 07:00–11:59")
    a2.set_title("One dot per hospital", loc="left", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig3_clock_time.png", dpi=180)
    plt.close(fig)

    # ---------- Figure 4: the shortcut signal ----------
    g = gaps.sort_values("rate_ratio")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axvline(1, color=GRAY, lw=1)
    ax.errorbar(
        g["rate_ratio"],
        range(len(g)),
        xerr=[g["rate_ratio"] - g["ci_low"], g["ci_high"] - g["rate_ratio"]],
        fmt="o",
        color=BLUE,
        ecolor="#84b9f3",
        elinewidth=2,
        ms=6,
        mec="white",
    )
    ax.set_yticks(range(len(g)), g.index)
    ax.set_xscale("log")
    ticks = [t for t in [0.5, 1, 2, 4, 8] if g["ci_low"].min() / 1.2 <= t <= g["ci_high"].max() * 1.2]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(
        f"Tests per patient-day, died ÷ survived (95% CI; {summary['deaths_kept']} deaths, "
        f"{summary['stays_kept']} stays)"
    )
    ax.set_title(
        "Patients who die get tested more often, before any value is read", loc="left", color=TEXT, fontsize=10
    )
    fig.tight_layout()
    fig.savefig(out / "fig4_died_vs_survived.png", dpi=180)
    plt.close(fig)

    print(pd.Series(summary).to_string())
    print("\nVariation across hospitals:\n", var.round(2).to_string())
    print("\nDied/survived test-rate ratio:\n", gaps.round(2).to_string())
    print(f"\nMorning share 07-12h: median {morning.median():.3f}, range {morning.min():.3f}-{morning.max():.3f}")
    print("\nMedian profile by teaching status:\n", by_type.round(2).to_string())


if __name__ == "__main__":
    main()
