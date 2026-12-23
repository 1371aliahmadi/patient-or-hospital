"""E3: BAT through the same stress test and eICU transfer as DeepEHR (analysis plan, section 6d).

    python scripts/bat/run_bat.py --mimic-run mimic4 --eicu-run eicu --bat-dir C:\\EHR-data\\work\\bat

Needs, besides poh's own dependencies: torch and x-transformers==1.16.23. Inputs: YAIB Mortality24
cohorts in <bat-dir>/cohorts_out/mortality24/{miiv,eicu} (ricu, YAIB-cohorts @ 8d02f46) and the
released checkpoint <bat-dir>/model.ckpt (Katja-Jagd/bat-pretrained-mimiciii-mimiciv-base, revision
289bf47). Scores are cached under <bat-dir>/scores/ (patient-level, outside the repo), so a rerun
continues; aggregates go to results/bat/<mimic-run>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from poh.bat import (  # noqa: E402
    LAB_TO_YAIB,
    PLAN_YAIB,
    YAIB_DYNAMIC,
    YaibPreprocessor,
    bat_scenarios,
    embed,
    forecast_check,
    grid_from_cohort,
    load_bat,
    replay_grid,
)
from poh.config import get_paths, project_root  # noqa: E402
from poh.deepehr_fixes import apply_all as apply_deepehr_fixes  # noqa: E402
from poh.deepehr_run import MortalityHead  # noqa: E402
from poh.hypotheses import (  # noqa: E402
    _paired,
    h2_profile_vs_control,
    h2b_discretionary_vs_routine_labs,
    h3_dose_response,
    h4_meta_regression,
)
from poh.scenarios import build_scenarios, summarise  # noqa: E402
from poh.transfer import eligible_sites, hospital_metrics  # noqa: E402

COVARIATES = ("apache_pred_mortality", "median_age", "beds", "teaching")
CKPT_SHA256 = "534b37723c3a393eb597d80afb8a1c1bb20c358b0bb2a8327be89b970e934271"


def read_cohort(d: Path):
    dyn = pq.read_table(d / "dyn.parquet", columns=["stay_id", "time", *YAIB_DYNAMIC]).to_pandas()
    sta = pq.read_table(d / "sta.parquet").to_pandas()
    outc = pq.read_table(d / "outc.parquet").to_pandas().set_index("stay_id")["label"].astype(int)
    return dyn, sta, outc


def deepehr_split(mrun: Path) -> pd.DataFrame:
    """ICU stay id -> DeepEHR partition, and whether the stay is one of DeepEHR's stress-test stays."""
    reg = pd.read_csv(
        mrun / "dataset" / "train_test.csv", encoding="utf-8-sig", usecols=["SAMPLE_ID", "SOURCE_STAY", "PARTITION"]
    )
    meta = pd.read_csv(
        mrun / "Stage1data" / "MIMIC4" / "Audit" / "cohort_metadata_NOT_INPUT.csv",
        usecols=["STAY", "ICUSTAY_ID"],
        low_memory=False,
    )
    m = reg.merge(meta, left_on="SOURCE_STAY", right_on="STAY", how="inner", validate="one_to_one")
    m["stay_id"] = pd.to_numeric(m["ICUSTAY_ID"], errors="coerce").astype("Int64")
    test = set(pd.read_parquet(mrun / "stress" / "scores" / "original__seed0.parquet").index.astype(int))
    m["stress_test"] = m["SAMPLE_ID"].isin(test)
    m["partition"] = m["PARTITION"].str.lower()
    return m.dropna(subset=["stay_id"]).set_index("stay_id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-run", required=True)
    ap.add_argument("--eicu-run", required=True)
    ap.add_argument("--bat-dir", type=Path, required=True)
    ap.add_argument("--n-hospitals", type=int, default=20)
    ap.add_argument("--min-stays", type=int, default=100)
    ap.add_argument("--min-deaths", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--alarm-rate", type=float, default=0.10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--skip-transfer", action="store_true")
    ap.add_argument("--extra", choices=["per-lab"], help="exploratory (deviations 23 Dec): per-lab removal")
    ap.add_argument("--deepehr", type=Path, default=project_root() / "third_party" / "DeepEHR")
    args = ap.parse_args()
    apply_deepehr_fixes(args.deepehr)

    import torch

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    paths = get_paths()
    mrun, erun = paths.work("deepehr", args.mimic_run), paths.work("deepehr", args.eicu_run)
    out = project_root() / "results" / "bat" / args.mimic_run
    out.mkdir(parents=True, exist_ok=True)
    cache = args.bat_dir / "scores"
    cache.mkdir(parents=True, exist_ok=True)
    info: dict = {"device": device, "checkpoint": "Katja-Jagd/bat-pretrained-mimiciii-mimiciv-base@289bf4714e9a"}

    ckpt = args.bat_dir / "model.ckpt"
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    if sha != CKPT_SHA256:
        raise SystemExit(f"model.ckpt sha256 {sha} is not the pinned checkpoint's")
    model = load_bat(ckpt, device)
    info["checkpoint_sha256"] = sha

    # Stays: YAIB's MIMIC-IV cohort restricted to our DeepEHR TRAIN (head) and stress-test stays.
    dyn, sta, outc = read_cohort(args.bat_dir / "cohorts_out" / "mortality24" / "miiv")
    split = deepehr_split(mrun)
    cohort = pd.Index(outc.index.astype(int))
    train_ids = cohort[split["partition"].reindex(cohort).eq("train").to_numpy()]
    test_ids = cohort[split["stress_test"].reindex(cohort).fillna(False).to_numpy(bool)]
    info.update(
        cohort_stays=len(cohort),
        train_stays=len(train_ids),
        test_stays=len(test_ids),
        test_deaths=int(outc.loc[test_ids].sum()),
    )
    print(
        f"[bat] cohort {len(cohort):,}; TRAIN {len(train_ids):,}; stress-test {len(test_ids):,} "
        f"({info['test_deaths']} ICU deaths); device {device}"
    )

    Xtr, Str = grid_from_cohort(dyn, sta, train_ids)
    prep = YaibPreprocessor.fit(Xtr, Str)
    Ztr, Mtr, Ss, T = prep.transform(Xtr, Str)
    fc = forecast_check(model, Ztr[:5000], Mtr[:5000], Ss[:5000], T, device, batch=args.batch)
    info["forecast_check_train5000"] = fc
    print(
        f"[bat] forecast check (2 h ahead, scaled MSE): BAT {fc['mse_bat']:.4f} "
        f"vs persistence {fc['mse_persistence']:.4f}"
    )
    head = MortalityHead.fit(
        pd.DataFrame(embed(model, Ztr, Mtr, Ss, T, device, args.batch), index=train_ids), outc.loc[train_ids]
    )
    del Xtr, Ztr, Mtr, Ss

    Xte, Ste = grid_from_cohort(dyn, sta, test_ids)
    Xall = grid_from_cohort(dyn, sta, cohort)[0]  # observed cells per lab over the whole MIMIC-IV cohort
    counts = pd.Series({v: int((~np.isnan(Xall[:, YAIB_DYNAMIC.index(v)])).sum()) for v in PLAN_YAIB})
    del Xall
    info["observed_cells_per_lab"] = counts.to_dict()
    labels = outc.loc[test_ids]

    def score(name: str, ratio, seed: int) -> pd.Series:
        f = cache / f"{name}__seed{seed}.parquet"
        if f.exists():
            return pd.read_parquet(f)["p"]
        Z, M, S, T_ = prep.transform(replay_grid(Xte, ratio, seed), Ste)
        p = head.score(pd.DataFrame(embed(model, Z, M, S, T_, device, args.batch), index=test_ids))
        p.to_frame("p").to_parquet(f)
        return p

    # 1. Stress test: DeepEHR's hospitals and removal ratios, controls matched on BAT's grid.
    ss = build_scenarios(
        mrun,
        erun,
        paths.dataset("eicu"),
        args.deepehr / "HarmoICU" / "mapping" / "Mapping_observation.csv",
        n_hospitals=args.n_hospitals,
        min_stays=args.min_stays,
    )
    scen = bat_scenarios(ss, counts)
    p0 = score("original", None, args.seed)
    threshold = float(np.quantile(p0, 1 - args.alarm_rate))
    rows = [summarise("original", "", np.nan, [p0], p0, labels, threshold)]
    print(f"[bat] TEST AUROC unchanged: {rows[0]['auroc']:.4f}; {len(scen)} scenarios x {args.seeds} seeds")
    if args.extra == "per-lab":
        from poh.extra_scenarios import PER_LAB_LEVELS, slug

        emb_file = cache.parent / "test_embeddings.parquet"  # patient-level: stays outside the repo
        if not emb_file.exists():  # for the embedding probe (deviations 23 Dec)
            Z, M, S, T_ = prep.transform(Xte, Ste)
            e = pd.DataFrame(embed(model, Z, M, S, T_, device, args.batch), index=test_ids)
            e.columns = [f"e{k}" for k in range(e.shape[1])]
            e.to_parquet(emb_file)
        extra = []
        for lab, var in LAB_TO_YAIB.items():
            if var not in PLAN_YAIB:
                continue
            for keep, seeds in PER_LAB_LEVELS:
                kind = f"lab{int(keep * 100):02d}"
                ps = [score(f"{kind}_{slug(lab)}", {var: keep}, s) for s in seeds]
                extra.append({**summarise(kind, slug(lab), np.nan, ps, p0, labels, threshold), "lab": slug(lab)})
                print(f"[bat] {extra[-1]}")
        dest = project_root() / "results" / "limitations" / "per_lab_bat.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(extra).to_csv(dest, index=False)
        print(f"[bat] wrote {dest}")
        return
    for k, (kind, site, ratio) in enumerate(scen, 1):
        ps = [score(f"{kind}_{site}", ratio, args.seed + s) for s in range(args.seeds)]
        rows.append(summarise(kind, site, float(ss.dist[site]), ps, p0, labels, threshold))
        pd.DataFrame(rows).to_csv(out / "stress_summary.csv", index=False)
        if k % 12 == 0:
            print(f"[bat] {k}/{len(scen)} scenarios")
    summary = pd.DataFrame(rows)
    hyp = [h2_profile_vs_control(summary), h2b_discretionary_vs_routine_labs(summary), h3_dose_response(summary)]
    pd.DataFrame(hyp).to_csv(out / "hypotheses_stress.csv", index=False)
    for h in hyp:
        print(f"[bat] {h}")

    # 2. Comparison with DeepEHR (section 6d): per hospital, ratio difference; median with bootstrap CI.
    def ratios(s: pd.DataFrame) -> pd.Series:
        w = _paired(s)
        w.index = w.index.astype(float)  # DeepEHR's file also has site "mix" rows, so its sites read as text
        return w["hospital"] / w["control"]

    deep = ratios(pd.read_csv(project_root() / "results" / "stress" / args.mimic_run / "stress_summary.csv"))
    j = pd.concat([ratios(summary), deep], axis=1, keys=["bat", "deepehr"]).dropna()
    diff = (j["bat"] - j["deepehr"]).to_numpy()
    rng = np.random.default_rng(args.seed)
    boot = np.median(rng.choice(diff, size=(10_000, len(diff)), replace=True), axis=1)
    j.assign(difference=j["bat"] - j["deepehr"]).to_csv(out / "comparison_with_deepehr.csv", index_label="site")
    cmp_row = {
        "median_difference_bat_minus_deepehr": float(np.median(diff)),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "bat_median_ratio": float(j["bat"].median()),
        "deepehr_median_ratio": float(j["deepehr"].median()),
        "bat_higher_in": int((diff > 0).sum()),
        "n_hospitals": len(diff),
    }
    pd.DataFrame([cmp_row]).to_csv(out / "comparison_summary.csv", index=False)
    info["comparison"] = cmp_row
    print(
        f"[bat] ratio BAT {cmp_row['bat_median_ratio']:.3f} vs DeepEHR {cmp_row['deepehr_median_ratio']:.3f}; "
        f"median difference {cmp_row['median_difference_bat_minus_deepehr']:.3f} "
        f"(95% CI {cmp_row['ci95_low']:.3f} to {cmp_row['ci95_high']:.3f})"
    )
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    if args.skip_transfer:
        return

    # 3. Real transfer to eICU: per-hospital AUROC and H4 with DeepEHR's distances and covariates.
    Xte = None  # free the TEST grid; the stress test is done
    edyn, esta, eoutc = read_cohort(args.bat_dir / "cohorts_out" / "mortality24" / "eicu")
    f = cache / "eicu_scores.parquet"
    if f.exists():
        pe = pd.read_parquet(f)["p"]
    else:
        ids, parts = pd.Index(eoutc.index.astype(int)), []
        for a in range(0, len(ids), 20_000):
            chunk = ids[a : a + 20_000]
            Z, M, S, T_ = prep.transform(*grid_from_cohort(edyn, esta, chunk))
            parts.append(head.score(pd.DataFrame(embed(model, Z, M, S, T_, device, args.batch), index=chunk)))
            print(f"[bat] eICU scored {a + len(chunk):,} / {len(ids):,}")
        pe = pd.concat(parts)
        pe.to_frame("p").to_parquet(f)
    hosp_of = pd.read_csv(paths.dataset("eicu") / "patient.csv.gz", usecols=["patientunitstayid", "hospitalid"])
    hosp_of = hosp_of.set_index("patientunitstayid")["hospitalid"]
    stays = pd.DataFrame({"p": pe, "y": eoutc.reindex(pe.index), "site": hosp_of.reindex(pe.index)}).dropna()
    metrics = hospital_metrics(stays, n_boot=args.n_boot, seed=args.seed)
    x = pd.read_csv(project_root() / "results" / "transfer" / args.mimic_run / "per_hospital.csv", index_col="site")[
        ["ordering_distance", *COVARIATES]
    ]
    table = metrics.join(x)
    table.loc[metrics.index[metrics["n_stays"] >= args.min_stays]].to_csv(out / "transfer_per_hospital.csv")
    t4 = table.loc[eligible_sites(metrics, args.min_stays, args.min_deaths)]
    h4 = h4_meta_regression(t4, covariates=COVARIATES)
    h4u = {**h4_meta_regression(t4), "hypothesis": "H4 (unadjusted, descriptive)"}
    pd.DataFrame([h4, h4u]).to_csv(out / "hypotheses_transfer.csv", index=False)
    info.update(
        eicu_stays=len(stays),
        eicu_deaths=int(stays["y"].sum()),
        eicu_eligible_hospitals=len(t4),
        eicu_median_auroc=float(t4["auroc"].median()),
    )
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"[bat] eICU per-hospital AUROC median {t4['auroc'].median():.4f} over {len(t4)} hospitals")
    for h in (h4, h4u):
        print(f"[bat] {h}")


if __name__ == "__main__":
    main()
