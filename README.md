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

## Setup (Windows)

Clone once (skip this if you already have the folder):

```
git clone --recurse-submodules https://github.com/1371aliahmadi/patient-or-hospital.git
```

Then, inside the `patient-or-hospital` folder (Anaconda Prompt shown; with plain Python use `py -3.10 -m venv .venv` and `.venv\Scripts\activate` instead of the two conda lines):

```
git submodule update --init
conda create -n poh python=3.10 -y
conda activate poh
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r third_party\DeepEHR\requirements.txt
pip install -e ".[dev]"
pytest
python -c "import torch; print(torch.cuda.is_available())"
```

The last line should print `True` (GPU found).

Data lives outside the project, in one folder set once:

```
setx POH_DATA_ROOT C:\EHR-data
```

Close the terminal, open a new one (then `conda activate poh` and `cd` back), and check:

```
python -m poh.config
```

## Get the data

```
physionet login
python scripts\download_physionet.py mimic4
python scripts\download_physionet.py eicu zigong
```

`physionet login` (PhysioNet's official client, installed with the project) opens your browser once to sign in. Downloads resume after interruptions: rerun the same command. Details and the AWS route: [docs/data_download.md](docs/data_download.md).

## Run

| Step | Command |
|---|---|
| Hospital ordering profiles | `python scripts/explore_eicu_ordering.py --dataset eicu` |
| DeepEHR pipeline test (demo, tiny) | `python scripts/deepehr/pipeline.py --name demo --raw MIMIC4=mimic4_demo --pilot` |
| DeepEHR pretraining on MIMIC-IV | `python scripts/deepehr/pipeline.py --name mimic4 --raw MIMIC4=mimic4 --epochs 30 --run-epochs 1` |
| eICU through HarmoICU (for hospital profiles) | `python scripts/deepehr/pipeline.py --name eicu --raw eICU=eicu --steps stage1` |
| Ordering stress test | `python scripts/stress/run_stress.py --mimic-run mimic4 --eicu-run eicu --n-hospitals 20` |
| Alarm budgets, teaching demo (synthetic, no data needed) | `python scripts/alarms_demo.py` |
| Paper figures + hypothesis tests (layout preview: `--template`) | `python scripts/paper/make_figures.py --template` |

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
