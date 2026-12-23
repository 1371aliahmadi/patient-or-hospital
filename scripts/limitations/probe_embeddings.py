"""Do the frozen embeddings encode which labs were measured? (exploratory, deviations 23 Dec 2026)

Ridge probes (5-fold CV, alpha by inner CV) from frozen test-stay embeddings to three targets per plan lab:
  count  log(1 + number of results in the model's input window)
  mix    log share of that lab among all plan-lab results (half-count smoothing)
  resid  count after removing what hours observed and total plan-lab results predict (out of fold)
Each probe is repeated on shuffled targets. DeepEHR: 48 h window; BAT (if its embeddings exist): 24 h.

    python scripts/limitations/probe_embeddings.py --mimic-run mimic4 [--bat-dir C:/EHR-data/work/bat]
Writes results/limitations/probe_r2.csv (aggregates only).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from poh.config import get_paths, project_root  # noqa: E402
from poh.deepehr_run import load_embeddings  # noqa: E402
from poh.harmo import load_stage1  # noqa: E402
from poh.stress import DISCRETIONARY_LABS, ROUTINE_LABS  # noqa: E402

ALPHAS = np.logspace(-2, 4, 13)


def targets(labs: pd.DataFrame, stays: pd.DataFrame, stay_ids: pd.Index, window: float) -> dict[str, pd.DataFrame]:
    plan = [n for n in (*DISCRETIONARY_LABS, *ROUTINE_LABS) if n in set(labs["lab"])]
    w = labs[(labs["t_hours"] >= 0) & (labs["t_hours"] < window) & labs["stay_id"].isin(set(stay_ids))]
    C = w.groupby(["stay_id", "lab"]).size().unstack(fill_value=0).reindex(index=stay_ids, columns=plan).fillna(0)
    tot = C.sum(axis=1)
    hours = stays.set_index("stay_id")["los_hours"].reindex(stay_ids).clip(upper=window).fillna(window)
    Y = np.log1p(C)
    mix = np.log((C + 0.5).div(tot + 0.5 * C.shape[1], axis=0))
    kf = KFold(5, shuffle=True, random_state=0)
    L = np.column_stack([np.log1p(hours.to_numpy()), np.log1p(tot.to_numpy())])
    resid = Y.copy()
    for c in Y.columns:
        resid[c] = Y[c] - cross_val_predict(LinearRegression(), L, Y[c].to_numpy(), cv=kf)
    return {"count": Y, "mix": mix, "resid": resid, "_share_with_result": (C > 0).mean()}


def probe(X: np.ndarray, T: dict[str, pd.DataFrame], model: str) -> pd.DataFrame:
    kf = KFold(5, shuffle=True, random_state=0)
    rng = np.random.default_rng(0)
    rows = []
    for target in ("count", "mix", "resid"):
        for lab in T[target].columns:
            y = T[target][lab].to_numpy()
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
            r2 = r2_score(y, cross_val_predict(m, X, y, cv=kf))
            ys = rng.permutation(y)
            r2s = r2_score(ys, cross_val_predict(m, X, ys, cv=kf))
            rows.append(
                {
                    "model": model,
                    "target": target,
                    "lab": lab,
                    "r2": r2,
                    "r2_shuffled": r2s,
                    "share_stays_with_result": float(T["_share_with_result"][lab]),
                    "n_stays": len(y),
                }
            )
            print(rows[-1])
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-run", required=True)
    ap.add_argument("--model", default="pretrain")
    ap.add_argument("--bat-dir", type=Path)
    ap.add_argument("--skip-deepehr", action="store_true")
    args = ap.parse_args()
    mrun = get_paths().work("deepehr", args.mimic_run)
    stays, labs = load_stage1(mrun / "Stage1data" / "MIMIC4", site_name="MIMIC-IV")
    reg = pd.read_csv(mrun / "dataset" / "train_test.csv", encoding="utf-8-sig").set_index("SAMPLE_ID")
    p0 = pd.read_parquet(mrun / "stress" / "scores" / "original__seed0.parquet")  # the 9,143 labelled TEST stays
    out = []
    if not args.skip_deepehr:
        emb = load_embeddings(mrun / "runs" / args.model / "embeddings", "test").loc[p0.index]
        sid = pd.Index(reg.loc[p0.index, "SOURCE_STAY"].astype(str))
        out.append(probe(emb.to_numpy(), targets(labs, stays, sid, 48.0), "DeepEHR"))
    f = args.bat_dir / "test_embeddings.parquet" if args.bat_dir else None
    if f is not None and f.exists():
        e = pd.read_parquet(f)
        sid = pd.Index("MIMIC4_" + e.index.astype(str))
        out.append(probe(e.to_numpy(), targets(labs, stays, sid, 24.0), "BAT"))
    elif f is not None:
        print(f"[probe] no BAT embeddings at {f}; run run_bat.py --extra per-lab first")
    if not out:
        print("[probe] nothing to probe; probe_r2.csv left unchanged")
        return
    dest = project_root() / "results" / "limitations" / "probe_r2.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    new = pd.concat(out, ignore_index=True)
    if dest.exists():  # keep the other model's rows
        old = pd.read_csv(dest)
        new = pd.concat([old[~old["model"].isin(new["model"])], new], ignore_index=True)
    new.to_csv(dest, index=False)
    print(f"[probe] wrote {dest}")


if __name__ == "__main__":
    main()
