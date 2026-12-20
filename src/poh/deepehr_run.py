"""Run a pretrained DeepEHR encoder on a packaged dataset and score mortality.

Shared by the stress test (scripts/stress) and the real-transfer analysis
(scripts/transfer). Everything here touches patient-level files, which live
under POH_WORK_ROOT, outside the repository.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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


def load_embeddings(folder: Path, split: str) -> pd.DataFrame:
    """Exported embeddings of one split, indexed by SAMPLE_ID."""
    x = np.load(folder / f"{split}_embeddings.npy")
    idx = pd.read_parquet(folder / f"{split}_index.parquet")
    return pd.DataFrame(x, index=idx["sample_id"].astype(int).to_numpy())


def encode(
    work: Path,
    dataset: Path,
    model_run: Path,
    deepehr: Path,
    device: str,
    stats: Path,
    splits: str = "test",
) -> pd.DataFrame:
    """Convert `dataset` with frozen normalisation `stats` and export embeddings with the frozen encoder.

    `work` is a scratch folder (deepehr_input/ and run/ are written there). The
    checkpoint of `model_run` is linked, never modified. `splits`: test, train or both.
    """
    model_dir = deepehr / "DeepEHR"
    emb = deepehr / "HarmoICU" / "dataset" / "type_embeddings"
    inp, run = work / "deepehr_input", work / "run"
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
            splits,
            "--export-batch-size",
            "16",
            "--num-workers",
            "0",
        ],
        cwd=model_dir,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    if splits == "both":
        return pd.concat([load_embeddings(run / "embeddings", s) for s in ("train", "test")])
    return load_embeddings(run / "embeddings", splits)


def mortality_labels(dataset: Path) -> pd.Series:
    """HarmoICU 48 h-landmark in-hospital mortality, indexed by SAMPLE_ID."""
    lab = pd.read_csv(dataset / "LABEL" / "mortality.csv", encoding="utf-8-sig")
    return lab.set_index("SAMPLE_ID")["LABEL"]


@dataclass
class MortalityHead:
    """Analysis plan: logistic regression (C = 0.1) on standardised frozen TRAIN embeddings."""

    scaler: StandardScaler
    model: LogisticRegression

    @classmethod
    def fit(cls, emb: pd.DataFrame, labels: pd.Series) -> MortalityHead:
        ids = [i for i in emb.index if i in labels.index]
        scaler = StandardScaler().fit(emb.loc[ids])
        model = LogisticRegression(max_iter=2000, C=0.1).fit(scaler.transform(emb.loc[ids]), labels.loc[ids])
        return cls(scaler, model)

    def score(self, emb: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict_proba(self.scaler.transform(emb))[:, 1], index=emb.index)
