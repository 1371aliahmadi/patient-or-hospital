"""E3 (analysis plan, section 6d): BAT on YAIB's hourly grid, with the same removal-only replay.

The checkpoint is read without unpickling it: its pickle is walked with stand-ins for every class
it names, and the tensors are rebuilt from the archive's raw arrays. No code stored in the file can
run. The grid is YAIB's Mortality24 cohort (ricu); preprocessing is YAIB's recipe (scale on TRAIN,
missing indicator, carry forward, zero fill), refitted on our MIMIC-IV TRAIN stays (deviations log).
"""

from __future__ import annotations

import io
import pickle
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from poh.stress import DISCRETIONARY_LABS, ROUTINE_LABS, matched_uniform_ratios, removal_ratios

# Column order the checkpoint was trained on (its `trained_columns`).
YAIB_DYNAMIC = (
    "alb alp alt ast be bicar bili bili_dir bnd bun ca cai ck ckmb cl crea crp dbp fgn fio2 glu hgb hr "
    "inr_pt k lact lymph map mch mchc mcv methb mg na neut o2sat pco2 ph phos plt po2 ptt resp sbp temp "
    "tnt urine wbc"
).split()
YAIB_STATIC = ("age", "sex", "height", "weight")
N_BINS = 24  # the checkpoint's input_size is (batch, 48, 24)

# Plan labs (DeepEHR names) -> YAIB variables. Troponin I has no YAIB variable.
LAB_TO_YAIB = {
    "Lactate": "lact",
    "pH": "ph",
    "Arterial Partial Pressure of Oxygen": "po2",
    "Troponin T": "tnt",
    "Bilirubin": "bili",
    "Creatinine": "crea",
    "Potassium": "k",
    "Sodium": "na",
    "Glucose": "glu",
    "White Blood Cells (Count)": "wbc",
    "Platelets": "plt",
    "Hemoglobin": "hgb",
    "Magnesium": "mg",
}
PLAN_YAIB = [LAB_TO_YAIB[n] for n in (*DISCRETIONARY_LABS, *ROUTINE_LABS) if n in LAB_TO_YAIB]
DISC_YAIB = [LAB_TO_YAIB[n] for n in DISCRETIONARY_LABS if n in LAB_TO_YAIB]
ROUT_YAIB = [LAB_TO_YAIB[n] for n in ROUTINE_LABS if n in LAB_TO_YAIB]


# ---------------------------------------------------------------- checkpoint, without unpickling


class _Stub(dict):
    """Stands in for every class the pickle names; records its arguments and runs nothing."""

    def __init__(self, name, args=()):
        super().__init__()
        self.name, self.args, self.state = name, args, None

    def __call__(self, *a, **k):
        return _Stub(self.name, a)

    def __setstate__(self, s):
        self.state = s

    __hash__ = object.__hash__


class _ODict(dict):
    def __setstate__(self, s):
        pass


_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "BoolStorage": np.bool_,
}


def read_checkpoint(path: Path):
    """(hyper_parameters as stand-ins, state_dict as numpy arrays) of a Lightning checkpoint."""
    z = zipfile.ZipFile(path)
    pkl = next(n for n in z.namelist() if n.endswith("/data.pkl"))
    root = pkl[: -len("/data.pkl")]

    class Safe(pickle.Unpickler):
        def find_class(self, module, name):
            return _ODict if (module, name) == ("collections", "OrderedDict") else _Stub(f"{module}.{name}")

        def persistent_load(self, pid):  # ('storage', <StorageType stub>, key, location, numel)
            return ("storage", pid[1].name.split(".")[-1], str(pid[2]), int(pid[4]))

    obj = Safe(io.BytesIO(z.read(pkl))).load()
    out = {}
    for k, t in obj["state_dict"].items():
        if not (isinstance(t, _Stub) and t.name.endswith("_rebuild_tensor_v2")):
            raise ValueError(f"unexpected entry {k}: {getattr(t, 'name', type(t))}")
        (_, stype, key, numel), offset, size, stride = t.args[:4]
        dt = np.dtype(_DTYPES[stype])
        buf = np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dt, count=numel)
        out[k] = np.lib.stride_tricks.as_strided(
            buf[offset:], shape=tuple(size), strides=tuple(s * dt.itemsize for s in stride)
        ).copy()
    return obj["hyper_parameters"], out, obj.get("trained_columns")


def load_bat(path: Path, device: str = "cpu"):
    """The released BAT encoder + forecasting head, weights loaded strictly, in eval mode."""
    import torch

    from poh.bat_model import BATForecaster, EncoderClassifierCrossParallel, ForecastingHead

    hp, sd, cols = read_checkpoint(path)
    if cols is not None:
        assert list(cols[2:50]) == YAIB_DYNAMIC, "checkpoint's dynamic column order differs"
    sizes = hp["input_size"].args[0]
    enc = EncoderClassifierCrossParallel(
        device=device,
        pooling=hp["pooling"],
        value_embed_size=hp["value_embed_size"],
        layers=hp["layers"],
        heads=hp["heads"],
        dropout=hp["dropout"],
        attn_dropout=hp["attn_dropout"],
        use_mask=hp["use_mask"],
        sensors_count=sizes[1],
        max_timepoint_count=sizes[2],
        static_count=len(YAIB_STATIC),
    )
    head = ForecastingHead(
        input_dim=2 * (enc.sensor_encoding_out + enc.embed_out) + enc.static_out, **hp["prediction_head_kwargs"]
    )
    model = BATForecaster(enc, head)
    state = {k[len("model.") :]: torch.from_numpy(v) for k, v in sd.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


# ---------------------------------------------------------------- grid and YAIB preprocessing


def grid_from_cohort(dyn: pd.DataFrame, sta: pd.DataFrame, stay_ids) -> tuple[np.ndarray, pd.DataFrame]:
    """Raw hourly values (stays x 48 x 24, NaN = not measured) and the static table, for `stay_ids`."""
    stay_ids = pd.Index(stay_ids)
    d = dyn[dyn["stay_id"].isin(stay_ids)].copy()
    h = d["time"]
    d["h"] = (h.dt.total_seconds() // 3600 if hasattr(h, "dt") else h).astype(int)
    d = d[(d["h"] >= 0) & (d["h"] < N_BINS)]
    X = np.full((len(stay_ids), len(YAIB_DYNAMIC), N_BINS), np.nan, dtype=np.float32)
    i = stay_ids.get_indexer(d["stay_id"])
    X[i[:, None], np.arange(len(YAIB_DYNAMIC))[None, :], d["h"].to_numpy()[:, None]] = d[YAIB_DYNAMIC].to_numpy(
        np.float32
    )
    s = sta.set_index("stay_id").reindex(stay_ids)[list(YAIB_STATIC)]
    return X, s


@dataclass
class YaibPreprocessor:
    """YAIB's recipe: StandardScaler on TRAIN (missing values ignored), missing indicator,
    carry forward, then zero (= the TRAIN mean); static numeric scaled and zero-filled, sex label-encoded."""

    mean: np.ndarray
    std: np.ndarray
    s_mean: pd.Series
    s_std: pd.Series
    sex_mode: str

    @classmethod
    def fit(cls, X: np.ndarray, sta: pd.DataFrame) -> YaibPreprocessor:
        mean = np.nanmean(X, axis=(0, 2))
        std = np.nanstd(X, axis=(0, 2))
        std[~(std > 0)] = 1.0
        num = sta[["age", "height", "weight"]].astype(float)
        s_std = num.std(ddof=0).replace(0, 1.0)
        return cls(np.nan_to_num(mean), std, num.mean(), s_std, str(sta["sex"].mode().iloc[0]))

    def transform(self, X: np.ndarray, sta: pd.DataFrame):
        """(values, observed mask, static, time in minutes) as BAT's dataset hands them to the model."""
        Z = (X - self.mean[None, :, None]) / self.std[None, :, None]
        obs = ~np.isnan(Z)
        idx = np.where(obs, np.arange(Z.shape[2])[None, None, :], 0)
        np.maximum.accumulate(idx, axis=2, out=idx)
        Z = np.take_along_axis(Z, idx, axis=2)  # carry forward the last observed value
        Z = np.nan_to_num(Z, nan=0.0).astype(np.float32)
        num = ((sta[["age", "height", "weight"]].astype(float) - self.s_mean) / self.s_std).fillna(0.0)
        sex = (sta["sex"].fillna(self.sex_mode) == "Male").astype(float)  # LabelEncoder: Female 0, Male 1
        static = np.column_stack([num["age"], sex, num["height"], num["weight"]]).astype(np.float32)
        time = np.arange(N_BINS, dtype=np.float32) * 60.0
        return Z, obs.astype(np.float32), static, time


def embed(model, Z, M, S, time, device: str = "cpu", batch: int = 512) -> np.ndarray:
    """Frozen BAT embedding (the encoder's pooled output) for every stay."""
    import torch

    out = []
    with torch.no_grad():
        for a in range(0, len(Z), batch):
            b = slice(a, a + batch)
            t = torch.from_numpy(np.broadcast_to(time, (len(Z[b]), len(time))).copy()).to(device)
            e = model.encoder_class(
                torch.from_numpy(Z[b]).to(device),
                torch.from_numpy(S[b]).to(device),
                t,
                torch.from_numpy(M[b]).to(device),
            )
            out.append(e.float().cpu().numpy())
    return np.concatenate(out)


def forecast_check(model, Z, M, S, time, device: str = "cpu", window: int = 22, batch: int = 512) -> dict:
    """Mean squared error of BAT's 2-hour forecast vs persistence, on observed cells of the next two hours
    (scaled units), from the first `window` hours. A pretrained model should beat persistence."""
    import torch

    se_bat = se_last = n = 0.0
    with torch.no_grad():
        for a in range(0, len(Z), batch):
            b = slice(a, a + batch)
            zo, mo, so = Z[b, :, :window], M[b, :, :window], S[b]
            t = torch.from_numpy(np.broadcast_to(time[:window], (len(zo), window)).copy()).to(device)
            pred = (
                model(
                    torch.from_numpy(np.ascontiguousarray(zo)).to(device),
                    torch.from_numpy(so).to(device),
                    t,
                    torch.from_numpy(np.ascontiguousarray(mo)).to(device),
                )
                .cpu()
                .numpy()
            )
            target, tmask = Z[b, :, window : window + 2], M[b, :, window : window + 2].astype(bool)
            last = np.repeat(zo[:, :, -1:], 2, axis=2)
            se_bat += float(((pred - target) ** 2)[tmask].sum())
            se_last += float(((last - target) ** 2)[tmask].sum())
            n += float(tmask.sum())
    return {"mse_bat": se_bat / n, "mse_persistence": se_last / n, "cells": int(n)}


# ---------------------------------------------------------------- scenarios and replay


def bat_scenarios(ss, cell_counts: pd.Series) -> list[tuple[str, object, dict[str, float]]]:
    """The DeepEHR scenarios (same hospitals and removal ratios) on YAIB's labs, with each control
    matched on BAT's own grid: it removes the same expected number of observed hourly cells."""
    out = []
    for site in ss.chosen:
        r = removal_ratios(ss.hosp.loc[site], ss.src)
        r = pd.Series({LAB_TO_YAIB[n]: float(v) for n, v in r.items() if n in LAB_TO_YAIB}).reindex(PLAN_YAIB).dropna()
        out += [("hospital", site, r.to_dict()), ("control", site, matched_uniform_ratios(r, cell_counts).to_dict())]
        for g, labs in (("disc", DISC_YAIB), ("rout", ROUT_YAIB)):
            rg = r.reindex([n for n in labs if n in r.index])
            if rg.empty:
                continue
            ctrl = matched_uniform_ratios(rg, cell_counts, labs=list(r.index))
            out += [(g, site, rg.to_dict()), (f"{g}ctrl", site, ctrl.to_dict())]
    return out


def replay_grid(X: np.ndarray, ratio_by_var: dict[str, float] | None, seed: int) -> np.ndarray:
    """Removal-only replay on the raw grid: each observed hourly cell of a listed variable is kept
    with probability min(ratio, 1). Variables are visited in the checkpoint's column order."""
    if not ratio_by_var:
        return X
    rng = np.random.default_rng(seed)
    Y = X.copy()
    for j, v in enumerate(YAIB_DYNAMIC):
        if v not in ratio_by_var:
            continue
        r = min(float(ratio_by_var[v]), 1.0)
        col = Y[:, j, :]
        obs = ~np.isnan(col)
        drop = rng.random(int(obs.sum())) >= r
        vals = col[obs]
        vals[drop] = np.nan
        col[obs] = vals
    return Y
