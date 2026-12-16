"""Where the data lives.

Patient data never lives inside this repository. Credentialed PhysioNet data
(MIMIC-IV, eICU, Zigong) may not be shared with third parties, so it stays in
one folder outside the project, set by the POH_DATA_ROOT environment variable:

    Windows (PowerShell, once):   setx POH_DATA_ROOT C:\\EHR-data
    Linux/macOS:                  export POH_DATA_ROOT=~/EHR-data

Expected layout under POH_DATA_ROOT (created by scripts/download_physionet.py):

    eicu-crd/2.0/                       full eICU
    mimiciv/3.1/                        full MIMIC-IV (hosp/, icu/)
    icu-infection-zigong-fourth/1.0/    Zigong
    eicu-crd-demo/2.0.1/                open demo
    mimic-iv-demo/2.2/                  open demo

Intermediate files with patient rows (HarmoICU, DeepEHR inputs, checkpoints)
go to POH_WORK_ROOT, default <POH_DATA_ROOT>/work.

Check the setup with:  python -m poh.config
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_ROOT = Path("C:/EHR-data") if sys.platform == "win32" else Path.home() / "EHR-data"

# PhysioNet project slug and version for every dataset the project uses.
DATASETS: dict[str, tuple[str, str, bool]] = {
    # name: (slug, version, open_access)
    "eicu": ("eicu-crd", "2.0", False),
    "mimic4": ("mimiciv", "3.1", False),
    "zigong": ("icu-infection-zigong-fourth", "1.0", False),
    "eicu_demo": ("eicu-crd-demo", "2.0.1", True),
    "mimic4_demo": ("mimic-iv-demo", "2.2", True),
}


@dataclass(frozen=True)
class Paths:
    data_root: Path
    work_root: Path

    def dataset(self, name: str) -> Path:
        """Folder of a dataset: <root>/<slug>/<version>, or <root>/<slug>-<version>
        as PhysioNet's own `physionet download` client saves it."""
        slug, version, _ = DATASETS[name]
        nested, flat = self.data_root / slug / version, self.data_root / f"{slug}-{version}"
        return flat if flat.is_dir() and not nested.is_dir() else nested

    def work(self, *parts: str) -> Path:
        return self.work_root.joinpath(*parts)


def get_paths() -> Paths:
    data_root = Path(os.environ.get("POH_DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser()
    work_root = Path(os.environ.get("POH_WORK_ROOT", data_root / "work")).expanduser()
    return Paths(data_root=data_root, work_root=work_root)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def check_outside_project(paths: Paths) -> None:
    """Refuse a data folder inside the repository: it could be committed or shared."""
    root = project_root()
    for p in (paths.data_root, paths.work_root):
        try:
            p.resolve().relative_to(root)
        except ValueError:
            continue
        raise RuntimeError(f"{p} is inside the project folder {root}. Keep patient data outside the repository.")


def main() -> None:
    paths = get_paths()
    print(f"POH_DATA_ROOT = {paths.data_root}")
    print(f"POH_WORK_ROOT = {paths.work_root}")
    check_outside_project(paths)
    for name, (_slug, _version, open_access) in DATASETS.items():
        p = paths.dataset(name)
        status = "found" if p.is_dir() and any(p.iterdir()) else "missing"
        print(f"  {name:12s} {status:8s} {p}  ({'open' if open_access else 'credentialed'})")


if __name__ == "__main__":
    main()
