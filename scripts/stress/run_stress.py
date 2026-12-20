"""Ordering stress test for a DeepEHR model pretrained on MIMIC-IV.

For each of the largest eICU hospitals, replay every MIMIC-IV TEST stay as if
that hospital had ordered the labs (poh.stress), re-encode it with the frozen
DeepEHR encoder, and score it with a mortality head trained on the original
TRAIN embeddings. A matched control with the same number of lab events, changed
equally for every lab, runs next to each hospital.

Scenarios follow docs/analysis_plan.md (amendment 1): removal-only replay by
default; per hospital, its full profile (H2) and its profile on the discretionary
or the routine labs only (H2b), each with a matched control; every scenario with
--seeds random seeds. Change in risk is reported on the logit scale.

Scores of every scenario and seed are cached under <mimic-run>/stress/scores/,
so rerunning the same command after a crash continues where it stopped.

    python scripts/stress/run_stress.py --mimic-run mimic4 --eicu-run eicu --n-hospitals 20

Inputs (under POH_WORK_ROOT/deepehr/):
    <mimic-run>/      pipeline.py output for MIMIC-IV (dataset/, normalization/, runs/<model>/)
    <eicu-run>/       pipeline.py output with at least --steps stage1 for eICU
Outputs:
    <mimic-run>/stress/<scenario>/      re-encoded scenarios (patient-level; stays outside the repo)
    results/stress/<mimic-run>/         aggregate tables and figures (safe to commit)
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from poh.config import get_paths, project_root  # noqa: E402
from poh.deepehr_fixes import apply_all as apply_deepehr_fixes  # noqa: E402
from poh.deepehr_run import MortalityHead, encode, load_embeddings, mortality_labels  # noqa: E402
from poh.harmo import lab_event_ids, load_eicu_orders, load_stage1  # noqa: E402
from poh.profiles import distance_to_source, ordering_profile  # noqa: E402
from poh.stress import (  # noqa: E402
    DISCRETIONARY_LABS,
    ROUTINE_LABS,
    delta_logit,
    matched_uniform_ratios,
    rate_ratios,
    removal_ratios,
    shift_events,
)
from poh.worst import mix_profiles, search_worst  # noqa: E402


def make_scenario_dataset(
    src: Path, dst: Path, test_ids: set[int], ratio_by_event: dict[int, float] | None, seed: int
) -> None:
    """Copy the packaged 48 h dataset, TEST stays only, with lab events shifted."""
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "INPUT" / "events").mkdir(parents=True)
    reg = pd.read_csv(src / "train_test.csv", encoding="utf-8-sig")
    reg = reg[reg["SAMPLE_ID"].isin(test_ids)]
    reg.to_csv(dst / "train_test.csv", index=False)
    for name in ("event_types.csv", "manifest.json"):
        shutil.copy2(src / "INPUT" / name, dst / "INPUT" / name)
    static = pd.read_parquet(src / "INPUT" / "static.parquet")
    static[static["SAMPLE_ID"].isin(test_ids)].to_parquet(dst / "INPUT" / "static.parquet", index=False)
    rng = np.random.default_rng(seed)
    for shard in sorted((src / "INPUT" / "events").glob("*.parquet")):
        table = pq.read_table(shard)
        ev = table.to_pandas()
        ev = ev[ev["SAMPLE_ID"].isin(test_ids)]
        if ev.empty:
            continue
        if ratio_by_event:
            ev = shift_events(ev, ratio_by_event, rng)
        pq.write_table(
            pa.Table.from_pandas(ev, schema=table.schema, preserve_index=False),
            dst / "INPUT" / "events" / shard.name,
            compression="zstd",
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-run", required=True)
    ap.add_argument("--eicu-run", required=True)
    ap.add_argument("--model", default="pretrain", help="runs/<model> inside the MIMIC run (pretrain or pilot)")
    ap.add_argument("--n-hospitals", type=int, default=20)
    ap.add_argument("--min-stays", type=int, default=100, help="eICU hospitals need this many stays for a profile")
    ap.add_argument("--alarm-rate", type=float, default=0.10, help="share of test stays alarmed at baseline")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0, help="first seed; seeds are seed, seed+1, ...")
    ap.add_argument("--seeds", type=int, default=5, help="random replays per scenario (analysis plan: 5)")
    ap.add_argument(
        "--replay",
        choices=["removal", "full"],
        default="removal",
        help="removal: thin only (confirmatory); full: also densify (exploratory)",
    )
    ap.add_argument("--no-groups", action="store_true", help="skip the H2b discretionary/routine scenarios")
    ap.add_argument(
        "--worst-shift",
        type=int,
        default=0,
        metavar="N",
        help="exploratory: search the hospitals' convex hull for the worst removal-only mixture, N evaluations "
        "(analysis plan: 60); 0 = off",
    )
    ap.add_argument("--deepehr", type=Path, default=project_root() / "third_party" / "DeepEHR")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    apply_deepehr_fixes(args.deepehr)
    paths = get_paths()
    mrun, erun = paths.work("deepehr", args.mimic_run), paths.work("deepehr", args.eicu_run)
    dataset, model_run = mrun / "dataset", mrun / "runs" / args.model
    stats = mrun / "normalization" / "robust_stats.json"
    out = args.out or project_root() / "results" / "stress" / args.mimic_run
    out.mkdir(parents=True, exist_ok=True)

    # 1. Ordering profiles in HarmoICU's shared vocabulary.
    m_stays, m_labs = load_stage1(mrun / "Stage1data" / "MIMIC4", site_name="MIMIC-IV")
    e_stays, e_labs = load_eicu_orders(
        erun / "Stage1data" / "eICU",
        paths.dataset("eicu"),
        args.deepehr / "HarmoICU" / "mapping" / "Mapping_observation.csv",
    )
    names = sorted(set(m_labs["lab"]) | set(e_labs["lab"]))
    src = ordering_profile(m_labs, m_stays, names, min_stays=1).iloc[0]
    hosp = ordering_profile(e_labs, e_stays, names, min_stays=args.min_stays)
    counts = e_stays["site"].value_counts()
    chosen = [s for s in counts.index if s in hosp.index][: args.n_hospitals]
    dist = distance_to_source(src, hosp.loc[chosen])
    print(f"[stress] {len(chosen)} eICU hospitals with >= {args.min_stays} stays; {len(names)} lab types")

    types = pd.read_csv(dataset / "INPUT" / "event_types.csv", encoding="utf-8-sig")
    id_of = {v: k for k, v in lab_event_ids(types, set(names)).items()}
    m_count = m_labs["lab"].value_counts()

    # 2. Mortality head on the original embeddings.
    labels = mortality_labels(dataset)
    base_emb = model_run / "embeddings"
    tr, te = load_embeddings(base_emb, "train"), load_embeddings(base_emb, "test")
    te_ids = [i for i in te.index if i in labels.index]
    head = MortalityHead.fit(tr, labels)
    reg = pd.read_csv(dataset / "train_test.csv", encoding="utf-8-sig")
    test_ids = set(reg.loc[reg["PARTITION"].str.lower() == "test", "SAMPLE_ID"].astype(int)) & set(te_ids)

    def score(emb: pd.DataFrame) -> pd.Series:
        ids = [i for i in te_ids if i in emb.index]
        return head.score(emb.loc[ids])

    # 3. Scenarios (analysis plan, amendment 1).
    make_ratios = removal_ratios if args.replay == "removal" else rate_ratios
    groups = {} if args.no_groups else {"disc": DISCRETIONARY_LABS, "rout": ROUTINE_LABS}
    plan_labs = [n for n in (*DISCRETIONARY_LABS, *ROUTINE_LABS) if n in names]
    missing = sorted(set(DISCRETIONARY_LABS + ROUTINE_LABS) - set(names))
    if missing:
        print(f"[stress] WARNING: plan labs absent from both databases' lab events: {missing}")

    def as_ids(r: pd.Series) -> dict[int, float]:
        return {id_of[n]: float(v) for n, v in r.items() if n in id_of}

    scenarios = []  # (kind, site, ratio_by_event)
    for site in chosen:
        r = make_ratios(hosp.loc[site], src)
        scenarios += [("hospital", site, as_ids(r)), ("control", site, as_ids(matched_uniform_ratios(r, m_count)))]
        for g, labs in groups.items():
            rg = r.reindex([n for n in labs if n in r.index])
            if rg.empty:
                continue
            ctrl = matched_uniform_ratios(rg, m_count, labs=[n for n in plan_labs if n in r.index])
            scenarios += [(g, site, as_ids(rg)), (f"{g}ctrl", site, as_ids(ctrl))]
    print(
        f"[stress] {len(scenarios)} scenarios x {args.seeds} seeds + original = "
        f"{1 + len(scenarios) * args.seeds} encoder runs ({args.replay} replay)"
    )

    cache = mrun / "stress" / "scores"  # patient-level: stays outside the repo
    cache.mkdir(parents=True, exist_ok=True)

    def run(name: str, ratio: dict[int, float] | None, seed: int) -> pd.Series:
        f = cache / f"{name}__seed{seed}.parquet"
        if f.exists():
            return pd.read_parquet(f)["p"]
        scn = mrun / "stress" / "work"
        make_scenario_dataset(dataset, scn / "dataset", test_ids, ratio, seed)
        p = score(encode(scn, scn / "dataset", model_run, args.deepehr, args.device, stats))
        p.to_frame("p").to_parquet(f)
        return p

    # 4. The original, re-encoded unchanged, is the baseline and sets the alarm threshold.
    p0 = run("original", None, args.seed)
    threshold = float(np.quantile(p0, 1 - args.alarm_rate))

    def summarise(kind: str, site, d: float, ps: list[pd.Series]) -> dict:
        common = p0.index
        for p in ps:
            common = common.intersection(p.index)
        P = np.column_stack([p.loc[common].to_numpy() for p in ps])  # stays x seeds
        base = p0.loc[common].to_numpy()[:, None]
        dl, dr = delta_logit(P, base), P - base
        y = labels.loc[common]
        auc = float(np.mean([roc_auc_score(y, P[:, k]) for k in range(P.shape[1])])) if y.nunique() == 2 else np.nan
        return {
            "scenario": f"{kind}_{site}" if site != "" else kind,
            "kind": kind,
            "site": site,
            "ordering_distance": d,
            "seeds": P.shape[1],
            "auroc": auc,
            "mean_abs_delta_logit": float(np.abs(dl).mean(axis=1).mean()),
            "mean_delta_logit": float(dl.mean()),
            "mean_abs_delta_risk": float(np.abs(dr).mean(axis=1).mean()),
            "mean_delta_risk": float(dr.mean()),
            "alarm_rate": float((P >= threshold).mean()),
            "n": len(common),
        }

    rows = [summarise("original", "", np.nan, [p0])]
    for kind, site, ratio in scenarios:
        ps = [run(f"{kind}_{site}", ratio, args.seed + k) for k in range(args.seeds)]
        rows.append(summarise(kind, site, dist[site], ps))
        print(f"[stress] {rows[-1]}")
        pd.DataFrame(rows).to_csv(out / "stress_summary.csv", index=False)

    # 5. Exploratory: worst realistic shift (analysis plan section 6). Each search step is one seed;
    # the single hospitals, already replayed with all seeds, enter the search as known points.
    if args.worst_shift:
        H = hosp.loc[chosen]
        done = pd.DataFrame(rows).set_index("scenario")
        known = [
            (np.eye(len(chosen))[i], done.loc[f"hospital_{site}", "mean_abs_delta_logit"])
            for i, site in enumerate(chosen)
        ]

        def mixture_ratios(w) -> dict[int, float]:
            return as_ids(removal_ratios(mix_profiles(w, H), src))

        def objective(w) -> float:
            tag = hashlib.md5(np.round(w, 6).tobytes()).hexdigest()[:10]
            p = run(f"worstsearch_{tag}", mixture_ratios(w), args.seed)
            common = p0.index.intersection(p.index)
            return float(np.abs(delta_logit(p.loc[common].to_numpy(), p0.loc[common].to_numpy())).mean())

        w, _, hist = search_worst(objective, len(chosen), n_eval=args.worst_shift, known=known, seed=args.seed)
        hist.columns = [*(f"w_{s}" for s in chosen), "mean_abs_delta_logit_one_seed"]
        hist.to_csv(out / "worst_shift_search.csv", index=False)
        worst = mix_profiles(w, H)
        d = float(distance_to_source(src, worst.to_frame("worst").T).iloc[0])
        r = removal_ratios(worst, src)
        for kind, ratio in (("worst", as_ids(r)), ("worstctrl", as_ids(matched_uniform_ratios(r, m_count)))):
            tag = hashlib.md5(np.round(w, 6).tobytes()).hexdigest()[:10]  # a new search never reuses old scores
            ps = [run(f"{kind}_{tag}", ratio, args.seed + k) for k in range(args.seeds)]
            rows.append(summarise(kind, "mix", d, ps))
            print(f"[stress] {rows[-1]}")
        pd.DataFrame(rows).to_csv(out / "stress_summary.csv", index=False)
    print(f"[stress] wrote {out / 'stress_summary.csv'}")


if __name__ == "__main__":
    main()
