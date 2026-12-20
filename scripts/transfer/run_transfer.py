"""Real transfer to unseen hospitals (analysis plan H4 and H5).

The DeepEHR encoder pretrained on MIMIC-IV and the mortality head fitted on its
TRAIN embeddings are applied unchanged to every eICU stay, using MIMIC-IV's
input normalisation. Per hospital we report AUROC (1,000 bootstrap resamples),
calibration-in-the-large and the ordering distance from MIMIC-IV, then test
whether AUROC falls with ordering distance after case-mix adjustment (H4).
The alarm threshold that flags 10% of MIMIC-IV TEST stays is carried to each
hospital, next to a label-free local threshold (H5).

    python scripts/transfer/run_transfer.py --mimic-run mimic4 --eicu-run eicu

Inputs (under POH_WORK_ROOT/deepehr/):
    <mimic-run>/   pipeline.py output for MIMIC-IV, through the export step
    <eicu-run>/    pipeline.py output for eICU with --steps stage1 stage2 align labels package
Outputs:
    <eicu-run>/transfer/<mimic-run>/   embeddings and per-stay scores (patient-level; outside the repo)
    results/transfer/<mimic-run>/      per-hospital table and hypothesis results (aggregates only)

H4 sample: hospitals with >= --min-stays stays and >= --min-deaths deaths.
H5 sample: hospitals with >= --min-stays stays (deaths are not needed to count alarms).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from poh.config import get_paths, project_root  # noqa: E402
from poh.deepehr_fixes import apply_all as apply_deepehr_fixes  # noqa: E402
from poh.deepehr_run import MortalityHead, encode, load_embeddings, mortality_labels  # noqa: E402
from poh.eicu import hospital_covariates  # noqa: E402
from poh.harmo import load_eicu_orders, load_stage1  # noqa: E402
from poh.hypotheses import h4_meta_regression, h5_budget_breaches  # noqa: E402
from poh.profiles import distance_to_source, ordering_profile  # noqa: E402
from poh.transfer import alarm_table, eligible_sites, home_threshold, hospital_metrics  # noqa: E402

COVARIATES = ("apache_pred_mortality", "median_age", "beds", "teaching")


def stays_with_scores(dataset: Path, stage1_db: Path, p: pd.Series) -> pd.DataFrame:
    """One row per scored, labelled stay: SAMPLE_ID -> source stay -> hospital, outcome, risk."""
    reg = pd.read_csv(dataset / "train_test.csv", encoding="utf-8-sig")
    meta = pd.read_csv(stage1_db / "Audit" / "cohort_metadata_NOT_INPUT.csv", low_memory=False)
    meta = meta[["STAY", "HOSPITAL_ID", "ICUSTAY_ID"]].rename(columns={"STAY": "SOURCE_STAY"})
    y = mortality_labels(dataset).rename("y")
    t = reg[["SAMPLE_ID", "SOURCE_STAY"]].merge(meta, on="SOURCE_STAY", how="inner", validate="one_to_one")
    t = t.join(y, on="SAMPLE_ID", how="inner").join(p.rename("p"), on="SAMPLE_ID", how="inner")
    return t.rename(columns={"HOSPITAL_ID": "site"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-run", required=True)
    ap.add_argument("--eicu-run", required=True)
    ap.add_argument("--model", default="pretrain", help="runs/<model> inside the MIMIC run")
    ap.add_argument("--min-stays", type=int, default=100)
    ap.add_argument("--min-deaths", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--budget", type=float, default=0.10, help="share of MIMIC-IV TEST stays flagged")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deepehr", type=Path, default=project_root() / "third_party" / "DeepEHR")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    apply_deepehr_fixes(args.deepehr)

    paths = get_paths()
    mrun, erun = paths.work("deepehr", args.mimic_run), paths.work("deepehr", args.eicu_run)
    m_data, e_data = mrun / "dataset", erun / "dataset"
    model_run = mrun / "runs" / args.model
    stats = mrun / "normalization" / "robust_stats.json"
    out = args.out or project_root() / "results" / "transfer" / args.mimic_run
    out.mkdir(parents=True, exist_ok=True)

    # 1. Head on MIMIC-IV TRAIN; home threshold on MIMIC-IV TEST.
    m_labels = mortality_labels(m_data)
    head = MortalityHead.fit(load_embeddings(model_run / "embeddings", "train"), m_labels)
    te = load_embeddings(model_run / "embeddings", "test")
    p_home = head.score(te.loc[[i for i in te.index if i in m_labels.index]])
    threshold = home_threshold(p_home, args.budget)
    print(f"[transfer] home threshold {threshold:.4f} flags {args.budget:.0%} of {len(p_home)} MIMIC-IV TEST stays")

    # 2. eICU embeddings with the frozen encoder and MIMIC-IV normalisation (cached).
    work = erun / "transfer" / args.mimic_run
    scores_file = work / f"scores_{args.model}.parquet"
    if scores_file.exists():
        p = pd.read_parquet(scores_file)["p"]
    else:
        emb = encode(work, e_data, model_run, args.deepehr, args.device, stats, splits="both")
        p = head.score(emb)
        p.to_frame("p").to_parquet(scores_file)
    stays = stays_with_scores(e_data, erun / "Stage1data" / "eICU", p)
    print(f"[transfer] {len(stays):,} labelled eICU stays in {stays['site'].nunique()} hospitals")

    # 3. Per-hospital metrics, ordering distance and case-mix covariates.
    metrics = hospital_metrics(stays, n_boot=args.n_boot, seed=args.seed)
    m_stays, m_labs = load_stage1(mrun / "Stage1data" / "MIMIC4", site_name="MIMIC-IV")
    e_stays, e_labs = load_eicu_orders(
        erun / "Stage1data" / "eICU",
        paths.dataset("eicu"),
        args.deepehr / "HarmoICU" / "mapping" / "Mapping_observation.csv",
    )
    names = sorted(set(m_labs["lab"]) | set(e_labs["lab"]))
    src = ordering_profile(m_labs, m_stays, names, min_stays=1).iloc[0]
    hosp = ordering_profile(e_labs, e_stays, names, min_stays=1)
    dist = distance_to_source(src, hosp)
    cov = hospital_covariates(paths.dataset("eicu"), stays["ICUSTAY_ID"])
    table = metrics.join(dist).join(cov).join(alarm_table(stays, threshold, args.budget))
    h5_sites = metrics.index[metrics["n_stays"] >= args.min_stays]
    table.loc[h5_sites].to_csv(out / "per_hospital.csv")  # data rule: no hospital below --min-stays

    # 4. H4 on eligible hospitals; H5 on hospitals with enough stays.
    h4_sites = eligible_sites(metrics, args.min_stays, args.min_deaths)
    t4 = table.loc[h4_sites]
    complete = t4.dropna(subset=["auroc", "auroc_se", "ordering_distance", *COVARIATES])
    print(f"[transfer] H4: {len(h4_sites)} eligible hospitals, {len(complete)} with all covariates")
    h4 = h4_meta_regression(t4, covariates=COVARIATES)
    h4_unadjusted = {**h4_meta_regression(t4), "hypothesis": "H4 (unadjusted, descriptive)"}
    h5 = h5_budget_breaches(table.loc[h5_sites, "flagged_share_home"], budget=args.budget)
    results = [h4, h4_unadjusted, h5]
    pd.DataFrame(results).to_csv(out / "hypotheses_h4_h5.csv", index=False)
    (out / "run_info.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "home_threshold": threshold,
                "budget": args.budget,
                "n_home_test_stays": len(p_home),
                "n_eicu_stays": len(stays),
                "n_hospitals_h4": len(h4_sites),
                "n_hospitals_h4_complete_covariates": len(complete),
                "n_hospitals_h5": len(h5_sites),
            },
            indent=2,
        )
    )
    for r in results:
        print(f"[transfer] {r}")
    print(f"[transfer] wrote {out}")


if __name__ == "__main__":
    main()
