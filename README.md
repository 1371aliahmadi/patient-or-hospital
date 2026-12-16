# Patient or Hospital?

[![ci](https://github.com/1371aliahmadi/patient-or-hospital/actions/workflows/ci.yml/badge.svg)](https://github.com/1371aliahmadi/patient-or-hospital/actions/workflows/ci.yml)

**Do ICU foundation models learn the patient's physiology, or the hospital's habits?** Hospitals differ in which lab tests they order, how often and at what time of day. A model can learn those habits instead of the patient's body, and then fail in a hospital with different habits. This project measures that for DeepEHR, an ICU foundation model, and asks whether ordering habits predict where it fails.

Plan: [docs/research_plan.md](docs/research_plan.md) · Data rules: [docs/data_governance.md](docs/data_governance.md)

## First result: hospitals order tests very differently (eICU demo)

46 hospitals with at least 15 stays, 861 stays in total:

- **Hospitals disagree most on lactate.** The 90th-percentile hospital orders it about 16× as often per patient-day as the 10th-percentile hospital. Routine labs (creatinine, potassium, WBC) differ only about 2×.
- **Lactate is also the strongest outcome signal without reading any value.** Patients who die get about 4× as many lactate tests per patient-day in the first 48 h (95% CI 2.6–6.0×).
- **Timing differs too.** Between 12% and 87% of a hospital's lab results arrive between 07:00 and noon.

The test whose ordering best signals death is the one hospitals disagree on most. These are demo numbers (56 deaths). The full-eICU run replaces them.

![ordering heatmap](results/eicu_demo/fig1_ordering_heatmap.png)
![died vs survived](results/eicu_demo/fig4_died_vs_survived.png)

## Setup (Windows, PowerShell)

```powershell
git clone --recurse-submodules https://github.com/1371aliahmadi/patient-or-hospital.git
cd patient-or-hospital
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # GPU build for the RTX 4060
pip install -r third_party\DeepEHR\requirements.txt
pip install -e ".[dev]"
pre-commit install
pytest
```

Data lives outside the project, in one folder set once:

```powershell
setx POH_DATA_ROOT C:\EHR-data      # then open a new terminal
python -m poh.config                # shows which datasets are found
```

## Get the data

```powershell
python scripts/download_physionet.py eicu_demo mimic4_demo            # open demos, no login
python scripts/download_physionet.py mimic4 --only hosp icu           # asks for your PhysioNet password
python scripts/download_physionet.py eicu zigong
```

## Run

| Step | Command |
|---|---|
| Hospital ordering profiles | `python scripts/explore_eicu_ordering.py --dataset eicu` |
| DeepEHR pipeline test (demo, tiny) | `python scripts/deepehr/pipeline.py --name demo --raw MIMIC4=mimic4_demo --pilot` |
| DeepEHR pretraining on MIMIC-IV | `python scripts/deepehr/pipeline.py --name mimic4 --raw MIMIC4=mimic4 --epochs 30 --run-epochs 1` |

Pretraining resumes from its last checkpoint: rerun the same command to continue, or raise `--run-epochs`.

### Why we pretrain DeepEHR ourselves

DeepEHR's official weights are gated behind access to all eight of its training databases. We pretrain the same architecture with the authors' code on MIMIC-IV only. One hospital goes in, so every eICU hospital and Zigong is truly unseen. `scripts/deepehr/` fills two gaps in the released code: it maps single-database builds onto DeepEHR's official 226-event vocabulary (`align_vocab.py`), and it refits the input normalisation the authors did not release (`fit_robust_stats.py`, TRAIN split only).

## Layout

```
src/poh/           config (data paths), eICU loader, ordering profiles
scripts/           runnable analyses and the DeepEHR pipeline
tests/             pytest
results/           aggregate tables and figures only (no patient rows)
docs/              research plan, data governance
third_party/       DeepEHR (git submodule, CC BY-NC 4.0)
```

## Licence

Code: MIT. DeepEHR: CC BY-NC 4.0 (its authors). PhysioNet data: governed by each dataset's data use agreement and never stored in this repository.
