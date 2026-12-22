"""Exploratory: how much does DeepEHR lose without treatment events? (deviations.md, 22 Dec 2026)

DeepEHR's eICU input has almost no medication, procedure or continuous-treatment
events, while MIMIC-IV's has all of them. This scores the MIMIC-IV TEST stays
twice with the frozen encoder and mortality head: unchanged, and with every
MED, PROC and CONT event removed (labs and vital signs kept). If AUROC falls to
about the eICU level, the missing treatment channel alone can explain the drop.

    python scripts/stress/run_treatment_ablation.py --mimic-run mimic4

Uses the stress test's cached unchanged scores (<mimic-run>/stress/scores/original__seed0.parquet)
when present. Writes results/stress/<mimic-run>/exploratory_treatment_ablation.csv (aggregates only).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from poh.config import get_paths, project_root  # noqa: E402
from poh.deepehr_fixes import apply_all as apply_deepehr_fixes  # noqa: E402
from poh.deepehr_run import (  # noqa: E402
    MortalityHead,
    encode,
    load_embeddings,
    make_scenario_dataset,
    mortality_labels,
)
from poh.stress import delta_logit  # noqa: E402

TREATMENT_TYPES = ("MED", "PROC", "CONT")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-run", required=True)
    ap.add_argument("--model", default="pretrain")
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--deepehr", type=Path, default=project_root() / "third_party" / "DeepEHR")
    args = ap.parse_args()
    apply_deepehr_fixes(args.deepehr)

    mrun = get_paths().work("deepehr", args.mimic_run)
    dataset, model_run = mrun / "dataset", mrun / "runs" / args.model
    stats = mrun / "normalization" / "robust_stats.json"
    labels = mortality_labels(dataset)
    head = MortalityHead.fit(load_embeddings(model_run / "embeddings", "train"), labels)
    te = load_embeddings(model_run / "embeddings", "test")
    reg = pd.read_csv(dataset / "train_test.csv", encoding="utf-8-sig")
    test_ids = set(reg.loc[reg["PARTITION"].str.lower() == "test", "SAMPLE_ID"].astype(int))
    test_ids &= {i for i in te.index if i in labels.index}

    def score(emb: pd.DataFrame) -> pd.Series:
        return head.score(emb.loc[[i for i in emb.index if i in test_ids]])

    cached = mrun / "stress" / "scores" / "original__seed0.parquet"
    work = mrun / "stress" / "treatment_ablation"
    if cached.exists():
        p0 = pd.read_parquet(cached)["p"]
    else:
        make_scenario_dataset(dataset, work / "original" / "dataset", test_ids, None, 0)
        p0 = score(
            encode(work / "original", work / "original" / "dataset", model_run, args.deepehr, args.device, stats)
        )

    types = pd.read_csv(dataset / "INPUT" / "event_types.csv", encoding="utf-8-sig")
    drop = types.loc[types["TYPE"].isin(TREATMENT_TYPES), "EVENT_ID"].astype(int)
    print(f"[ablation] removing {len(drop)} treatment event types ({', '.join(TREATMENT_TYPES)})")
    out_file = work / "scores_no_treatment.parquet"
    if out_file.exists():
        p1 = pd.read_parquet(out_file)["p"]
    else:
        make_scenario_dataset(dataset, work / "ablated" / "dataset", test_ids, {int(e): 0.0 for e in drop}, 0)
        p1 = score(encode(work / "ablated", work / "ablated" / "dataset", model_run, args.deepehr, args.device, stats))
        p1.to_frame("p").to_parquet(out_file)

    ids = p0.index.intersection(p1.index)
    y = labels.loc[ids].to_numpy(int)
    a0, a1 = p0.loc[ids].to_numpy(), p1.loc[ids].to_numpy()
    thr = float(np.quantile(a0, 1 - args.budget))
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(args.n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            diffs.append(roc_auc_score(y[i], a1[i]) - roc_auc_score(y[i], a0[i]))
    row = {
        "analysis": "exploratory treatment ablation (MIMIC-IV TEST)",
        "n_stays": len(ids),
        "auroc_unchanged": roc_auc_score(y, a0),
        "auroc_no_treatment": roc_auc_score(y, a1),
        "auroc_difference": roc_auc_score(y, a1) - roc_auc_score(y, a0),
        "difference_ci_low": float(np.quantile(diffs, 0.025)),
        "difference_ci_high": float(np.quantile(diffs, 0.975)),
        "mean_abs_delta_logit": float(np.abs(delta_logit(a1, a0)).mean()),
        "flagged_share_unchanged": float((a0 >= thr).mean()),
        "flagged_share_no_treatment": float((a1 >= thr).mean()),
        "sensitivity_unchanged": float((a0[y == 1] >= thr).mean()),
        "sensitivity_no_treatment": float((a1[y == 1] >= thr).mean()),
        "mean_predicted_unchanged": float(a0.mean()),
        "mean_predicted_no_treatment": float(a1.mean()),
        "observed_mortality": float(y.mean()),
    }
    out = project_root() / "results" / "stress" / args.mimic_run
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(out / "exploratory_treatment_ablation.csv", index=False)
    for k, v in row.items():
        print(f"[ablation] {k}: {v:.4f}" if isinstance(v, float) else f"[ablation] {k}: {v}")


if __name__ == "__main__":
    main()
