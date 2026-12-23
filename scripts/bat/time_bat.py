"""Time BAT's embedding on this machine at several batch sizes (prints aggregates only).

    python scripts/bat/time_bat.py --bat-dir C:\\EHR-data\\work\\bat
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from poh.bat import YAIB_DYNAMIC, YaibPreprocessor, embed, grid_from_cohort, load_bat  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bat-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--batches", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    args = ap.parse_args()
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch", torch.__version__, "| device", dev, end="")
    if dev == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f" | {p.name}, {p.total_memory / 2**30:.1f} GB")
    else:
        print()
    model = load_bat(args.bat_dir / "model.ckpt", dev)
    d = args.bat_dir / "cohorts_out" / "mortality24" / "miiv"
    ids = pq.read_table(d / "outc.parquet").to_pandas()["stay_id"].to_numpy()[: args.n]
    dyn = pq.read_table(d / "dyn.parquet", columns=["stay_id", "time", *YAIB_DYNAMIC]).to_pandas()
    dyn = dyn[dyn["stay_id"].isin(ids)]
    sta = pq.read_table(d / "sta.parquet").to_pandas()
    t0 = time.time()
    X, S = grid_from_cohort(dyn, sta, ids)
    Z, M, St, T = YaibPreprocessor.fit(X, S).transform(X, S)
    print(f"grid + preprocessing for {len(ids)} stays: {time.time() - t0:.2f} s")
    for b in args.batches:
        embed(model, Z[:b], M[:b], St[:b], T, dev, b)  # warm-up
        if dev == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        embed(model, Z, M, St, T, dev, b)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        peak = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB" if dev == "cuda" else ""
        print(f"batch {b:4d}: {len(ids) / dt:7.0f} stays/s{peak}")


if __name__ == "__main__":
    main()
