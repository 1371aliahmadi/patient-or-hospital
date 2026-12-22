"""Two simpler models for the comparison in the analysis plan (section 3, "Comparison with simpler models").

Both read the same packaged 48 h events as DeepEHR (SAMPLE_ID, HOURS, EVENT_ID, VALUE),
observations only (labs and vital signs), no static features, like DeepEHR's embedding.

- LightGBM on summary features: count, min, max and last value of each observation type.
- A GRU trained from scratch on an hourly grid: per observation type, the hour's mean
  value (robust-scaled on MIMIC-IV TRAIN, carried forward, 0 before the first) and a
  mask that marks hours with a measurement.

Settings are fixed here (my picks, written before any baseline result).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HOURS = 48
SEED = 0


def obs_event_ids(dataset: Path) -> list[int]:
    t = pd.read_csv(dataset / "INPUT" / "event_types.csv", encoding="utf-8-sig")
    return sorted(t.loc[t["TYPE"] == "OBS", "EVENT_ID"].astype(int))


def load_events(dataset: Path, sample_ids, obs_ids) -> pd.DataFrame:
    """Observation events of the given stays, read only from the shards that hold them."""
    ids = set(int(i) for i in sample_ids)
    reg = pd.read_csv(dataset / "train_test.csv", encoding="utf-8-sig", usecols=["SAMPLE_ID", "EVENT_SHARD"])
    shards = sorted(set(reg.loc[reg["SAMPLE_ID"].isin(ids), "EVENT_SHARD"]))
    keep = set(obs_ids)
    parts = []
    for name in shards:  # EVENT_SHARD is relative to the dataset folder, e.g. INPUT/events/part-0000.parquet
        ev = pq.read_table(dataset / str(name)).to_pandas()
        parts.append(ev[ev["SAMPLE_ID"].isin(ids) & ev["EVENT_ID"].isin(keep)])
    return obs_only(pd.concat(parts, ignore_index=True), obs_ids)


def obs_only(ev: pd.DataFrame, obs_ids) -> pd.DataFrame:
    ev = ev[ev["EVENT_ID"].isin(set(obs_ids)) & (ev["HOURS"] >= 0) & (ev["HOURS"] < HOURS)]
    return ev[["SAMPLE_ID", "HOURS", "EVENT_ID", "VALUE"]].astype(
        {"SAMPLE_ID": "int64", "EVENT_ID": "int64", "HOURS": "float64", "VALUE": "float64"}
    )


# --------------------------------------------------------------------------- LightGBM


def summary_features(ev: pd.DataFrame, sample_ids, obs_ids) -> pd.DataFrame:
    """Per stay and observation type: count, min, max, last value. Count 0 and NaN values if never measured."""
    ev = ev.sort_values(["SAMPLE_ID", "EVENT_ID", "HOURS"], kind="mergesort")
    g = ev.groupby(["SAMPLE_ID", "EVENT_ID"])["VALUE"]
    agg = pd.DataFrame({"count": g.size(), "min": g.min(), "max": g.max(), "last": g.last()})
    wide = agg.unstack("EVENT_ID")
    cols = pd.MultiIndex.from_product([["count", "min", "max", "last"], list(obs_ids)])
    wide = wide.reindex(index=pd.Index(list(sample_ids), name="SAMPLE_ID"), columns=cols)
    wide["count"] = wide["count"].fillna(0)
    wide.columns = [f"{stat}_{eid}" for stat, eid in wide.columns]
    return wide.astype("float32")


@dataclass
class LGBMBaseline:
    params: dict = field(
        default_factory=lambda: {
            "n_estimators": 2000,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.5,
            "random_state": SEED,
            "verbose": -1,
        }
    )
    model: object = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LGBMBaseline:
        import lightgbm as lgb
        from sklearn.model_selection import train_test_split

        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.1, stratify=y, random_state=SEED)
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict_proba(X)[:, 1], index=X.index)


# --------------------------------------------------------------------------- GRU


@dataclass
class GridScaler:
    """Robust scaling per observation type, fitted on TRAIN: (value - median) / IQR, clipped to [-10, 10]."""

    obs_ids: list[int]
    median: np.ndarray = None
    iqr: np.ndarray = None

    def fit(self, ev: pd.DataFrame) -> GridScaler:
        g = ev.groupby("EVENT_ID")["VALUE"]
        med = g.median().reindex(self.obs_ids)
        iqr = (g.quantile(0.75) - g.quantile(0.25)).reindex(self.obs_ids)
        self.median = med.fillna(0).to_numpy(float)
        self.iqr = iqr.where(iqr > 0, 1.0).fillna(1.0).to_numpy(float)
        return self


def hourly_grid(ev: pd.DataFrame, sample_ids, scaler: GridScaler) -> np.ndarray:
    """Array (stays, 48 hours, 2 x types): scaled value carried forward, then measured-this-hour mask."""
    sample_ids = list(sample_ids)
    col = {e: k for k, e in enumerate(scaler.obs_ids)}
    row = {s: k for k, s in enumerate(sample_ids)}
    n, f = len(sample_ids), len(scaler.obs_ids)
    vals = np.full((n, HOURS, f), np.nan, dtype=np.float32)
    mask = np.zeros((n, HOURS, f), dtype=np.float32)
    if len(ev):
        e = ev[ev["SAMPLE_ID"].isin(row.keys())]
        h = np.clip(np.floor(e["HOURS"].to_numpy()).astype(int), 0, HOURS - 1)
        c = e["EVENT_ID"].map(col).to_numpy()
        r = e["SAMPLE_ID"].map(row).to_numpy()
        v = e["VALUE"].to_numpy(float)
        z = np.clip((v - scaler.median[c]) / scaler.iqr[c], -10, 10)
        ok = np.isfinite(z)
        cell = pd.DataFrame({"r": r[ok], "h": h[ok], "c": c[ok], "z": z[ok]}).groupby(["r", "h", "c"])["z"].mean()
        ri, hi, ci = (cell.index.get_level_values(k).to_numpy() for k in ("r", "h", "c"))
        vals[ri, hi, ci] = cell.to_numpy(np.float32)
        mask[ri, hi, ci] = 1.0
    # carry forward along hours, 0 (the TRAIN median) before the first measurement
    last = np.where(np.isnan(vals), 0, np.arange(HOURS)[None, :, None])
    np.maximum.accumulate(last, axis=1, out=last)
    vals = np.nan_to_num(np.take_along_axis(vals, last, axis=1), nan=0.0)
    return np.concatenate([vals, mask], axis=2).astype(np.float16)


@dataclass
class GRUBaseline:
    """One-layer GRU (hidden 128) on the hourly grid; BCE loss, Adam 1e-3, batch 256,
    at most 30 epochs, early stopping on a 10% TRAIN validation split (patience 3)."""

    hidden: int = 128
    epochs: int = 30
    patience: int = 3
    batch: int = 256
    device: str = "cuda"
    net: object = None

    def _build(self, n_in: int):
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(self, n_in, hidden):
                super().__init__()
                self.gru = nn.GRU(n_in, hidden, batch_first=True)
                self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 1))

            def forward(self, x):
                _, h = self.gru(x)
                return self.out(h[-1]).squeeze(-1)

        torch.manual_seed(SEED)
        return Net(n_in, self.hidden)

    def fit(self, X: np.ndarray, y: np.ndarray) -> GRUBaseline:
        import torch

        dev = self.device if torch.cuda.is_available() else "cpu"
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(len(y))
        n_va = len(y) // 10
        va, tr = idx[:n_va], idx[n_va:]
        self.net = self._build(X.shape[2]).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        lossf = torch.nn.BCEWithLogitsLoss()
        best, bad, state = np.inf, 0, None
        for _ in range(self.epochs):
            self.net.train()
            for b in np.array_split(rng.permutation(tr), max(1, len(tr) // self.batch)):
                xb = torch.from_numpy(X[b].astype(np.float32)).to(dev)
                yb = torch.from_numpy(y[b].astype(np.float32)).to(dev)
                opt.zero_grad()
                lossf(self.net(xb), yb).backward()
                opt.step()
            p = self._logits(X[va], dev)
            vl = float(lossf(torch.from_numpy(p), torch.from_numpy(y[va].astype(np.float32))))
            if vl < best - 1e-4:
                best, bad = vl, 0
                state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(state)
        self.device = dev
        return self

    def _logits(self, X: np.ndarray, dev: str) -> np.ndarray:
        import torch

        self.net.eval()
        out = []
        with torch.no_grad():
            for k in range(0, len(X), 2048):
                out.append(self.net(torch.from_numpy(X[k : k + 2048].astype(np.float32)).to(dev)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def predict(self, X: np.ndarray, sample_ids) -> pd.Series:
        return pd.Series(1 / (1 + np.exp(-self._logits(X, self.device).astype(float))), index=list(sample_ids))
