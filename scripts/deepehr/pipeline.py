"""Build DeepEHR inputs from one or more ICU databases, pretrain, export embeddings.

One cross-platform script for the whole chain, so the same command runs on the
MIMIC-IV demo (here) and on full MIMIC-IV (Ali's laptop, Windows + RTX 4060):

  stage1     HarmoICU per-database processing          (run_stage1.py)
  stage2     combined event store, 0-168 h             (build_stage2_compressed_input.py)
  align      map event IDs to DeepEHR's official 226-type vocabulary
  labels     downstream labels                          (build_stage2_all_labels.py, via wrapper)
  package    final 48 h dataset                         (build_stage2_dataset.py, via wrapper)
  stats      TRAIN-only normalisation (robust_stats.json)
  convert    DeepEHR model input                        (build_DeepEHR_dataset.py)
  pretrain   self-supervised pretraining                (train.py)
  export     patient embeddings                         (train.py --export-only)
  mortality  linear mortality head on the embeddings    (DeepEHR_test/run_downstream.py)

Examples (from the repo root; data paths come from POH_DATA_ROOT, see poh.config):
    python scripts/deepehr/pipeline.py --name demo --raw MIMIC4=mimic4_demo --device cuda --pilot
    python scripts/deepehr/pipeline.py --name mimic4 --raw MIMIC4=mimic4 --device cuda --epochs 30 --run-epochs 1

--raw takes DB=dataset pairs; the dataset is a name from poh.config.DATASETS or a folder path.

Run a subset of steps with --steps, e.g. --steps pretrain export mortality.
Pretraining resumes from its last checkpoint when rerun with the same settings.
Everything under the work folder contains patient-level data. It lives under
POH_WORK_ROOT, outside the repository.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from poh.config import DATASETS, check_outside_project, get_paths, project_root  # noqa: E402
from poh.deepehr_fixes import apply_all as apply_deepehr_fixes  # noqa: E402

HERE = Path(__file__).resolve().parent
STEPS = ["stage1", "stage2", "align", "labels", "package", "stats", "convert", "pretrain", "export", "mortality"]


def run(cmd: list[str], cwd: Path) -> None:
    print(f"\n[pipeline] ({cwd.name})$ {' '.join(cmd)}", flush=True)
    subprocess.run([sys.executable, *cmd], cwd=cwd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name; outputs go to POH_WORK_ROOT/deepehr/<name>")
    ap.add_argument("--raw", nargs="+", required=True, help="DB=dataset pairs, e.g. MIMIC4=mimic4 eICU=eicu")
    ap.add_argument(
        "--deepehr",
        type=Path,
        default=project_root() / "third_party" / "DeepEHR",
        help="DeepEHR checkout (default: the third_party/DeepEHR submodule)",
    )
    ap.add_argument("--work", type=Path, help="override the work folder")
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--epochs", type=int, default=30, help="planned pretraining epochs (sets the LR schedule)")
    ap.add_argument("--run-epochs", type=int, default=1, help="epochs to run in this call; rerun to continue")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--pilot", action="store_true", help="tiny pretraining run to test the setup")
    ap.add_argument("--force", action="store_true", help="stage1: replace an existing Stage1 build")
    args = ap.parse_args()

    paths = get_paths()
    check_outside_project(paths)
    raw = {}
    for item in args.raw:
        db, ds = item.split("=", 1)
        raw[db] = str(paths.dataset(ds)) if ds in DATASETS else ds
    dbs = list(raw)
    for db, folder in raw.items():
        if not Path(folder).is_dir():
            hint = next((n for n in DATASETS if str(paths.dataset(n)) == folder), "<dataset>")
            raise SystemExit(
                f"{db} data not found at {folder}.\nDownload it first: python scripts/download_physionet.py {hint}"
            )
    w = (args.work or paths.work("deepehr", args.name)).resolve()
    if not (args.deepehr / "HarmoICU").is_dir():
        raise SystemExit(f"DeepEHR not found at {args.deepehr}. Run: git submodule update --init")
    harmo, model_dir, test_dir = args.deepehr / "HarmoICU", args.deepehr / "DeepEHR", args.deepehr / "DeepEHR_test"
    apply_deepehr_fixes(args.deepehr)
    emb = harmo / "dataset" / "type_embeddings"
    run_dir = w / "runs" / ("pilot" if args.pilot else "pretrain")
    py = lambda name: str(HERE / name)  # noqa: E731

    for step in args.steps:
        if step == "stage1":
            for db, path in raw.items():
                run(
                    [
                        "run_stage1.py",
                        "--db",
                        db,
                        "--data-dir",
                        path,
                        "--output-dir",
                        str(w / "Stage1data" / db),
                        "--no-progress",
                        *(["--force"] if args.force else []),
                    ],
                    harmo,
                )
        elif step == "stage2":
            run(
                [
                    "build_stage2_compressed_input.py",
                    "--stage1-root",
                    str(w / "Stage1data"),
                    "--out",
                    str(w / "Stage2data"),
                    "--dbs",
                    *dbs,
                    "--overwrite",
                ],
                harmo,
            )
        elif step == "align":
            run(
                [
                    py("align_vocab.py"),
                    "--input",
                    str(w / "Stage2data" / "INPUT"),
                    "--official",
                    str(emb / "type_embedding_index.csv"),
                ],
                harmo,
            )
        elif step == "labels":
            shutil.rmtree(w / "Stage2data" / ".LABEL_new_build", ignore_errors=True)
            shutil.rmtree(w / "Stage2data" / "LABEL", ignore_errors=True)
            run(
                [
                    py("build_labels_subset.py"),
                    "--dbs",
                    *dbs,
                    "--",
                    "--stage1-root",
                    str(w / "Stage1data"),
                    "--registry",
                    str(w / "Stage2data" / "train_test.csv"),
                    "--input-root",
                    str(w / "Stage2data" / "INPUT"),
                    "--out",
                    str(w / "Stage2data" / "LABEL"),
                ],
                harmo,
            )
        elif step == "package":
            run(
                [
                    py("build_dataset_subset.py"),
                    "--stage2-root",
                    str(w / "Stage2data"),
                    "--out",
                    str(w / "dataset"),
                    "--overwrite",
                ],
                harmo,
            )
        elif step == "stats":
            run(
                [
                    py("fit_robust_stats.py"),
                    "--dataset",
                    str(w / "dataset"),
                    "--out",
                    str(w / "normalization" / "robust_stats.json"),
                ],
                harmo,
            )
        elif step == "convert":
            shutil.rmtree(w / "deepehr_input", ignore_errors=True)
            run(
                [
                    "build_DeepEHR_dataset.py",
                    "--source",
                    str(w / "dataset"),
                    "--out",
                    str(w / "deepehr_input"),
                    "--stats",
                    str(w / "normalization" / "robust_stats.json"),
                    "--embedding-index",
                    str(emb / "type_embedding_index.csv"),
                    "--embedding-matrix",
                    str(emb / "type_embeddings.npy"),
                ],
                model_dir,
            )
        elif step == "pretrain":
            cmd = [
                "train.py",
                "--dataset-dir",
                str(w / "deepehr_input"),
                "--output-dir",
                str(run_dir),
                "--epochs",
                str(args.epochs),
                "--run-epochs",
                str(args.run_epochs),
                "--batch-size",
                str(args.batch_size),
                "--num-workers",
                "0",
                "--device",
                args.device,
            ]
            if args.device == "cuda":
                cmd.append("--amp")
            if args.pilot:
                cmd += ["--max-samples", "128", "--max-steps-per-epoch", "4", "--batch-size", "4"]
            run(cmd, model_dir)
        elif step == "export":
            cmd = [
                "train.py",
                "--dataset-dir",
                str(w / "deepehr_input"),
                "--output-dir",
                str(run_dir),
                "--epochs",
                str(args.epochs),
                "--device",
                args.device,
                "--export-only",
                "--export-format",
                "npy",
                "--export-splits",
                "both",
                "--export-batch-size",
                "16",
                "--num-workers",
                "0",
            ]
            if args.pilot:
                cmd += ["--max-samples", "128"]
            run(cmd, model_dir)
        elif step == "mortality":
            run(
                [
                    "run_downstream.py",
                    "--dataset-dir",
                    str(w / "dataset"),
                    "--embedding-dir",
                    str(run_dir / "embeddings"),
                    "--result-dir",
                    str(w / "downstream"),
                    "--model-name",
                    run_dir.name,
                    "--tasks",
                    "mortality",
                    "--head",
                    "linear",
                    "--device",
                    args.device,
                    "--force",
                ],
                test_dir,
            )


if __name__ == "__main__":
    main()
