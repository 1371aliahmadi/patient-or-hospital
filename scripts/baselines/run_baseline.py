"""Simpler models through the same stress test and real transfer as DeepEHR (analysis plan, section 3).

    python scripts/baselines/run_baseline.py --model lgbm --mimic-run mimic4 --eicu-run eicu
    python scripts/baselines/run_baseline.py --model gru  --mimic-run mimic4 --eicu-run eicu

Each model is trained on MIMIC-IV TRAIN stays with the 48 h mortality label, then
1. stress test: the same scenarios, seeds and removed events as DeepEHR (poh.scenarios),
   scored on the same 9,143 TEST stays -> H2, H2b, H3 for the baseline;
2. real transfer: every labelled eICU stay, per-hospital AUROC and the H4 meta-regression
   with the same covariates.
Scores are cached under <mimic-run>/baselines/<model>/ (patient-level, outside the repo), so
a rerun continues where it stopped. Aggregates go to results/baselines/<mimic-run>/<model>/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from poh.baselines import (  # noqa: E402
    GridScaler,
    GRUBaseline,
    LGBMBaseline,
    hourly_grid,
    load_events,
    obs_event_ids,
    obs_only,
    summary_features,
)
from poh.config import get_paths, project_root  # noqa: E402
from poh.deepehr_run import mortality_labels  # noqa: E402
from poh.hypotheses import (  # noqa: E402
    h2_profile_vs_control,
    h2b_discretionary_vs_routine_labs,
    h3_dose_response,
    h4_meta_regression,
)
from poh.scenarios import build_scenarios, load_test_shards, replay_test_events, summarise  # noqa: E402
from poh.transfer import eligible_sites, hospital_metrics, stays_with_scores  # noqa: E402

COVARIATES = ("apache_pred_mortality", "median_age", "beds", "teaching")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["lgbm", "gru"])
    ap.add_argument("--mimic-run", required=True)
    ap.add_argument("--eicu-run", required=True)
    ap.add_argument("--n-hospitals", type=int, default=20)
    ap.add_argument("--min-stays", type=int, default=100)
    ap.add_argument("--min-deaths", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--alarm-rate", type=float, default=0.10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-transfer", action="store_true")
    ap.add_argument("--extra", choices=["per-lab"], help="exploratory (deviations 23 Dec): per-lab removal")
    ap.add_argument("--deepehr", type=Path, default=project_root() / "third_party" / "DeepEHR")
    args = ap.parse_args()

    paths = get_paths()
    mrun, erun = paths.work("deepehr", args.mimic_run), paths.work("deepehr", args.eicu_run)
    dataset, e_data = mrun / "dataset", erun / "dataset"
    out = project_root() / "results" / "baselines" / args.mimic_run / args.model
    out.mkdir(parents=True, exist_ok=True)
    cache = mrun / "baselines" / args.model / "scores"
    cache.mkdir(parents=True, exist_ok=True)

    # Same scenarios as DeepEHR.
    ss = build_scenarios(
        mrun,
        erun,
        paths.dataset("eicu"),
        args.deepehr / "HarmoICU" / "mapping" / "Mapping_observation.csv",
        n_hospitals=args.n_hospitals,
        min_stays=args.min_stays,
    )
    print(f"[{args.model}] {len(ss.chosen)} hospitals, {len(ss.scenarios)} scenarios x {args.seeds} seeds")

    # Same stays as DeepEHR.
    labels = mortality_labels(dataset)
    reg = pd.read_csv(dataset / "train_test.csv", encoding="utf-8-sig")
    part = reg.set_index("SAMPLE_ID")["PARTITION"].str.lower()
    deepehr_original = mrun / "stress" / "scores" / "original__seed0.parquet"
    if deepehr_original.exists():
        test_ids = sorted(pd.read_parquet(deepehr_original).index.astype(int))
    else:
        test_ids = sorted(i for i in labels.index if part.get(i) == "test")
    train_ids = sorted(i for i in labels.index if part.get(i) == "train")
    obs = obs_event_ids(dataset)
    print(f"[{args.model}] TRAIN {len(train_ids):,} stays, TEST {len(test_ids):,} stays, {len(obs)} observation types")

    # Train on MIMIC-IV TRAIN.
    tr_ev = load_events(dataset, train_ids, obs)
    y_tr = labels.loc[train_ids].to_numpy(int)
    if args.model == "lgbm":
        model = LGBMBaseline().fit(summary_features(tr_ev, train_ids, obs), labels.loc[train_ids])

        def predict(ev: pd.DataFrame, ids) -> pd.Series:
            return model.predict(summary_features(ev, ids, obs))
    else:
        scaler = GridScaler(obs).fit(tr_ev)
        model = GRUBaseline(device=args.device).fit(hourly_grid(tr_ev, train_ids, scaler), y_tr)

        def predict(ev: pd.DataFrame, ids) -> pd.Series:
            return model.predict(hourly_grid(ev, ids, scaler), ids)

    del tr_ev

    # 1. Stress test.
    shards = load_test_shards(dataset, set(test_ids))

    def run(name: str, ratio, seed: int) -> pd.Series:
        f = cache / f"{name}__seed{seed}.parquet"
        if f.exists():
            return pd.read_parquet(f)["p"]
        p = predict(obs_only(replay_test_events(shards, ratio, seed), obs), test_ids)
        p.to_frame("p").to_parquet(f)
        return p

    p0 = run("original", None, args.seed)
    threshold = float(np.quantile(p0, 1 - args.alarm_rate))
    rows = [summarise("original", "", np.nan, [p0], p0, labels, threshold)]
    print(f"[{args.model}] TEST AUROC unchanged: {rows[0]['auroc']:.4f}")
    if args.extra == "per-lab":
        from poh.extra_scenarios import per_lab_scenarios

        extra = []
        for kind, lab, ratio, seeds in per_lab_scenarios(ss.id_of, ss.names):
            ps = [run(f"{kind}_{lab}", ratio, s) for s in seeds]
            extra.append({**summarise(kind, lab, np.nan, ps, p0, labels, threshold), "lab": lab})
            print(f"[{args.model}] {extra[-1]}")
        dest = project_root() / "results" / "limitations" / f"per_lab_{args.model}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(extra).to_csv(dest, index=False)
        print(f"[{args.model}] wrote {dest}")
        return
    for kind, site, ratio in ss.scenarios:
        ps = [run(f"{kind}_{site}", ratio, args.seed + k) for k in range(args.seeds)]
        rows.append(summarise(kind, site, float(ss.dist[site]), ps, p0, labels, threshold))
        pd.DataFrame(rows).to_csv(out / "stress_summary.csv", index=False)
    summary = pd.DataFrame(rows)
    hyp = [h2_profile_vs_control(summary), h2b_discretionary_vs_routine_labs(summary), h3_dose_response(summary)]
    pd.DataFrame(hyp).to_csv(out / "hypotheses_stress.csv", index=False)
    for h in hyp:
        print(f"[{args.model}] {h}")

    if args.skip_transfer:
        return

    # 2. Real transfer to eICU (same vocabulary: both builds are aligned to DeepEHR's 226 event types).
    e_types = pd.read_csv(e_data / "INPUT" / "event_types.csv", encoding="utf-8-sig")
    assert sorted(e_types.loc[e_types["TYPE"] == "OBS", "EVENT_ID"].astype(int)) == obs, "event vocabularies differ"
    e_labels = mortality_labels(e_data)
    scores_file = mrun / "baselines" / args.model / f"eicu_{args.eicu_run}_scores.parquet"
    if scores_file.exists():
        p_e = pd.read_parquet(scores_file)["p"]
    else:
        e_reg = pd.read_csv(e_data / "train_test.csv", encoding="utf-8-sig", usecols=["SAMPLE_ID", "EVENT_SHARD"])
        e_reg = e_reg[e_reg["SAMPLE_ID"].isin(e_labels.index)]
        parts = []
        shard_names = sorted(e_reg["EVENT_SHARD"].unique())
        for k in range(0, len(shard_names), 64):  # 64 shards at a time keeps memory bounded
            ids = sorted(e_reg.loc[e_reg["EVENT_SHARD"].isin(shard_names[k : k + 64]), "SAMPLE_ID"].astype(int))
            parts.append(predict(load_events(e_data, ids, obs), ids))
            print(f"[{args.model}] eICU scored {sum(len(p) for p in parts):,} / {len(e_reg):,}")
        p_e = pd.concat(parts)
        p_e.to_frame("p").to_parquet(scores_file)
    stays = stays_with_scores(e_data, erun / "Stage1data" / "eICU", p_e)
    metrics = hospital_metrics(stays, n_boot=args.n_boot, seed=args.seed)
    # Ordering distance and covariates exactly as in DeepEHR's H4 (scripts/transfer/run_transfer.py).
    deepehr_table = project_root() / "results" / "transfer" / args.mimic_run / "per_hospital.csv"
    if not deepehr_table.exists():
        raise SystemExit(f"Run DeepEHR's transfer first: {deepehr_table} is missing")
    x = pd.read_csv(deepehr_table, index_col="site")[["ordering_distance", *COVARIATES]]
    table = metrics.join(x)
    keep = metrics.index[metrics["n_stays"] >= args.min_stays]
    table.loc[keep].to_csv(out / "transfer_per_hospital.csv")
    t4 = table.loc[eligible_sites(metrics, args.min_stays, args.min_deaths)]
    h4 = h4_meta_regression(t4, covariates=COVARIATES)
    h4u = {**h4_meta_regression(t4), "hypothesis": "H4 (unadjusted, descriptive)"}
    pd.DataFrame([h4, h4u]).to_csv(out / "hypotheses_transfer.csv", index=False)
    print(f"[{args.model}] eICU per-hospital AUROC median {t4['auroc'].median():.4f} over {len(t4)} hospitals")
    for h in (h4, h4u):
        print(f"[{args.model}] {h}")


if __name__ == "__main__":
    main()
