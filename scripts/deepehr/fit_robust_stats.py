"""Fit DeepEHR's input normalisation (robust_stats.json) on the TRAIN split.

DeepEHR's converter needs a `robust_stats.json` that the authors did not
release. This recreates it from the schema their loader checks
(DeepEHR/build_DeepEHR_dataset.py: load_normalization):

    parameters.event_ids    official order of event_types.csv
    parameters.p1/p99       1st/99th percentile, used for clipping
    parameters.median       centre
    parameters.scale        IQR, or max((p99-p1)/6, 1e-3) when the IQR is ~0
    parameters.sample_counts

MED and CONT values are signed_log1p-transformed before fitting, because the
converter transforms them before applying these numbers. Event types with no
TRAIN values get the loader's documented fallback: median 0, scale 1, [-3, 3].
Only TRAIN stays are used, so no test information leaks into the inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True, help="HarmoICU dataset/ folder")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    types = pd.read_csv(args.dataset / "INPUT" / "event_types.csv", encoding="utf-8-sig")
    reg = pd.read_csv(args.dataset / "train_test.csv", usecols=["SAMPLE_ID", "PARTITION"])
    train_ids = set(reg.loc[reg["PARTITION"].str.upper().str.strip() == "TRAIN", "SAMPLE_ID"].astype(int))

    ev = pd.concat(
        pd.read_parquet(p, columns=["SAMPLE_ID", "EVENT_ID", "VALUE"])
        for p in sorted((args.dataset / "INPUT" / "events").glob("*.parquet"))
    )
    ev = ev[ev["SAMPLE_ID"].astype(int).isin(train_ids) & np.isfinite(ev["VALUE"].astype(float))]
    grouped = dict(tuple(ev.groupby("EVENT_ID")["VALUE"]))
    type_of = dict(zip(types["EVENT_ID"].astype(int), types["TYPE"], strict=False))

    p1s, p99s, meds, scales, counts = [], [], [], [], []
    for eid in types["EVENT_ID"].astype(int):
        vals = grouped.get(eid)
        if type_of[eid] == "PROC" or vals is None or len(vals) == 0:
            p1s.append(-3.0)
            p99s.append(3.0)
            meds.append(0.0)
            scales.append(1.0)
            counts.append(0 if type_of[eid] != "PROC" else int(0 if vals is None else len(vals)))
            continue
        v = vals.to_numpy(dtype=np.float64)
        if type_of[eid] in ("MED", "CONT"):
            v = signed_log1p(v)
        p1, q1, med, q3, p99 = np.percentile(v, [1, 25, 50, 75, 99])
        iqr = q3 - q1
        scale = iqr if iqr > 1e-6 else max((p99 - p1) / 6.0, 1e-3)
        p1s.append(float(p1))
        p99s.append(float(p99))
        meds.append(float(med))
        scales.append(float(scale))
        counts.append(int(len(v)))

    record = {
        "fitted_on": "TRAIN partition only",
        "source": str(args.dataset),
        "parameters": {
            "event_ids": types["EVENT_ID"].astype(int).tolist(),
            "p1": p1s,
            "p99": p99s,
            "median": meds,
            "scale": scales,
            "sample_counts": counts,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    fitted = sum(c > 0 for c, t in zip(counts, types["TYPE"], strict=False) if t != "PROC")
    print(f"[stats] {len(types)} event types; fitted {fitted} from {len(train_ids)} TRAIN stays -> {args.out}")


if __name__ == "__main__":
    main()
