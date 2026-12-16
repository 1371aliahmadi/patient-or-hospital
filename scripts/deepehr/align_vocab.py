"""Rewrite a HarmoICU Stage2 INPUT so its event IDs follow DeepEHR's official vocabulary.

HarmoICU numbers event types in the order it first meets them, so a build from
MIMIC-IV alone gets different IDs than the authors' eight-database build. The
official 226-type vocabulary ships with DeepEHR
(HarmoICU/dataset/type_embeddings/
# type_embedding_index.csv). Mapping our IDs to it
means (1) the label builder finds every event type it expects, and (2) the same
inputs can later be fed to the official pretrained weights.

Usage:
    python align_vocab.py --input Stage2data/INPUT \
        --official <DeepEHR>/HarmoICU/dataset/type_embeddings/type_embedding_index.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

KEY = ["TYPE", "NAME", "UNIT"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--official", type=Path, required=True)
    args = ap.parse_args()

    official = pd.read_csv(args.official, encoding="utf-8-sig")[["EVENT_ID", *KEY]]
    ours = pd.read_csv(args.input / "event_types.csv", encoding="utf-8-sig")
    marker = args.input / "vocab_aligned.json"
    if marker.exists():
        print("[align] already aligned, nothing to do")
        return

    m = ours.merge(official, on=KEY, how="left", suffixes=("", "_official"))
    unmatched = m[m["EVENT_ID_official"].isna()]
    if len(unmatched):
        raise SystemExit(f"[align] {len(unmatched)} event types not in the official vocabulary:\n{unmatched}")
    mapping = dict(zip(m["EVENT_ID"].astype(int), m["EVENT_ID_official"].astype(int), strict=False))

    for shard in sorted((args.input / "events").glob("part-*.parquet")):
        table = pq.read_table(shard)
        df = table.to_pandas()
        df["EVENT_ID"] = df["EVENT_ID"].astype(int).map(mapping).astype("uint16")
        df = df.sort_values(["SAMPLE_ID", "HOURS", "EVENT_ID"], kind="mergesort")
        out = pa.Table.from_pandas(df, schema=table.schema, preserve_index=False)
        pq.write_table(out, shard, compression="zstd", use_dictionary=["EVENT_ID"])

    official.to_csv(args.input / "event_types.csv", index=False, encoding="utf-8-sig")
    marker.write_text(json.dumps({"source_types": len(ours), "official_types": len(official)}))
    print(f"[align] remapped {len(mapping)} event types onto the official {len(official)}-type vocabulary")


if __name__ == "__main__":
    main()
