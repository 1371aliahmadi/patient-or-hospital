"""Ordering stress test for a DeepEHR model pretrained on MIMIC-IV.

For each of the largest eICU hospitals, replay every MIMIC-IV TEST stay as if
that hospital had ordered the labs (poh.stress), re-encode it with the frozen
DeepEHR encoder, and score it with a mortality head trained on the original
TRAIN embeddings. A matched control with the same number of lab events, changed
equally for every lab, runs next to each hospital.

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
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from poh.config import get_paths, project_root  # noqa: E402
from poh.harmo import lab_event_ids, load_stage1  # noqa: E402
from poh.profiles import ordering_profile, profile_distance  # noqa: E402
from poh.stress import matched_uniform_ratios, rate_ratios, shift_events  # noqa: E402

RUN_FILES = [
    "checkpoint_last.pt",
    "model_config.json",
    "method_config.json",
    "train_config.json",
    "input_embeddings_sha256.txt",
]


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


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


def encode(scn: Path, dataset: Path, model_run: Path, deepehr: Path, device: str, stats: Path) -> pd.DataFrame:
    """Convert a scenario with the frozen normalisation and export TEST embeddings."""
    model_dir = deepehr / "DeepEHR"
    emb = deepehr / "HarmoICU" / "dataset" / "type_embeddings"
    inp, run = scn / "deepehr_input", scn / "run"
    shutil.rmtree(inp, ignore_errors=True)
    py = sys.executable
    subprocess.run(
        [
            py,
            "build_DeepEHR_dataset.py",
            "--source",
            str(dataset),
            "--out",
            str(inp),
            "--stats",
            str(stats),
            "--embedding-index",
            str(emb / "type_embedding_index.csv"),
            "--embedding-matrix",
            str(emb / "type_embeddings.npy"),
        ],
        cwd=model_dir,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    for f in RUN_FILES:
        if (model_run / f).exists():
            link_or_copy(model_run / f, run / f)
    epochs = json.loads((model_run / "train_config.json").read_text()).get("epochs", 100)
    shutil.rmtree(run / "embeddings", ignore_errors=True)
    subprocess.run(
        [
            py,
            "train.py",
            "--dataset-dir",
            str(inp),
            "--output-dir",
            str(run),
            "--epochs",
            str(epochs),
            "--device",
            device,
            "--export-only",
            "--export-format",
            "npy",
            "--export-splits",
            "test",
            "--export-batch-size",
            "16",
            "--num-workers",
            "0",
        ],
        cwd=model_dir,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return load_embeddings(run / "embeddings", "test")


def load_embeddings(folder: Path, split: str) -> pd.DataFrame:
    x = np.load(folder / f"{split}_embeddings.npy")
    idx = pd.read_parquet(folder / f"{split}_index.parquet")
    return pd.DataFrame(x, index=idx["sample_id"].astype(int).to_numpy())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-run", required=True)
    ap.add_argument("--eicu-run", required=True)
    ap.add_argument("--model", default="pretrain", help="runs/<model> inside the MIMIC run (pretrain or pilot)")
    ap.add_argument("--n-hospitals", type=int, default=20)
    ap.add_argument("--min-stays", type=int, default=100, help="eICU hospitals need this many stays for a profile")
    ap.add_argument("--alarm-rate", type=float, default=0.10, help="share of test stays alarmed at baseline")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deepehr", type=Path, default=project_root() / "third_party" / "DeepEHR")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    paths = get_paths()
    mrun, erun = paths.work("deepehr", args.mimic_run), paths.work("deepehr", args.eicu_run)
    dataset, model_run = mrun / "dataset", mrun / "runs" / args.model
    stats = mrun / "normalization" / "robust_stats.json"
    out = args.out or project_root() / "results" / "stress" / args.mimic_run
    out.mkdir(parents=True, exist_ok=True)

    # 1. Ordering profiles in HarmoICU's shared vocabulary.
    m_stays, m_labs = load_stage1(mrun / "Stage1data" / "MIMIC4", site_name="MIMIC-IV")
    e_stays, e_labs = load_stage1(erun / "Stage1data" / "eICU")
    names = sorted(set(m_labs["lab"]) | set(e_labs["lab"]))
    src = ordering_profile(m_labs, m_stays, names, min_stays=1).iloc[0]
    hosp = ordering_profile(e_labs, e_stays, names, min_stays=args.min_stays)
    counts = e_stays["site"].value_counts()
    chosen = [s for s in counts.index if s in hosp.index][: args.n_hospitals]
    both = pd.concat([src.to_frame("MIMIC-IV").T, hosp.loc[chosen]])
    dist = profile_distance(both[[c for c in names if src.get(c, 0) > 0]])["MIMIC-IV"]
    print(f"[stress] {len(chosen)} eICU hospitals with >= {args.min_stays} stays; {len(names)} lab types")

    types = pd.read_csv(dataset / "INPUT" / "event_types.csv", encoding="utf-8-sig")
    id_of = {v: k for k, v in lab_event_ids(types, set(names)).items()}
    m_count = m_labs["lab"].value_counts()

    # 2. Mortality head on the original embeddings.
    labels = pd.read_csv(dataset / "LABEL" / "mortality.csv", encoding="utf-8-sig").set_index("SAMPLE_ID")["LABEL"]
    base_emb = model_run / "embeddings"
    tr, te = load_embeddings(base_emb, "train"), load_embeddings(base_emb, "test")
    tr_ids = [i for i in tr.index if i in labels.index]
    te_ids = [i for i in te.index if i in labels.index]
    scaler = StandardScaler().fit(tr.loc[tr_ids])
    head = LogisticRegression(max_iter=2000, C=0.1).fit(scaler.transform(tr.loc[tr_ids]), labels.loc[tr_ids])
    reg = pd.read_csv(dataset / "train_test.csv", encoding="utf-8-sig")
    test_ids = set(reg.loc[reg["PARTITION"].str.lower() == "test", "SAMPLE_ID"].astype(int)) & set(te_ids)

    def score(emb: pd.DataFrame) -> pd.Series:
        ids = [i for i in te_ids if i in emb.index]
        return pd.Series(head.predict_proba(scaler.transform(emb.loc[ids]))[:, 1], index=ids)

    # 3. Scenarios: original re-encoded (sanity), then each hospital and its matched control.
    scenarios = [("original", None, np.nan)]
    for site in chosen:
        r = rate_ratios(hosp.loc[site], src)
        ratio = {id_of[n]: float(v) for n, v in r.items() if n in id_of}
        ctrl = matched_uniform_ratios(r, m_count)
        ctrl_ratio = {id_of[n]: float(v) for n, v in ctrl.items() if n in id_of}
        scenarios += [(f"hospital_{site}", ratio, dist[site]), (f"control_{site}", ctrl_ratio, dist[site])]

    p0 = None
    rows = []
    for name, ratio, d in scenarios:
        scn = mrun / "stress" / name
        make_scenario_dataset(dataset, scn / "dataset", test_ids, ratio, args.seed)
        p = score(encode(scn, scn / "dataset", model_run, args.deepehr, args.device, stats))
        if p0 is None:
            p0 = p
            threshold = float(np.quantile(p0, 1 - args.alarm_rate))
        common = p.index.intersection(p0.index)
        y = labels.loc[common]
        rows.append(
            {
                "scenario": name,
                "kind": name.split("_")[0],
                "site": name.split("_", 1)[1] if "_" in name else "",
                "ordering_distance": d,
                "auroc": roc_auc_score(y, p.loc[common]) if y.nunique() == 2 else np.nan,
                "mean_abs_delta_risk": float((p.loc[common] - p0.loc[common]).abs().mean()),
                "mean_delta_risk": float((p.loc[common] - p0.loc[common]).mean()),
                "alarm_rate": float((p.loc[common] >= threshold).mean()),
                "n": len(common),
            }
        )
        print(f"[stress] {rows[-1]}")
        pd.DataFrame(rows).to_csv(out / "stress_summary.csv", index=False)
    print(f"[stress] wrote {out / 'stress_summary.csv'}")


if __name__ == "__main__":
    main()
