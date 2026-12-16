# Patient or Hospital?

**Question.** ICU foundation models such as DeepEHR are pretrained on hundreds of thousands of stays from many hospitals. Do they learn the patient's physiology, or the hospital's habits (which lab tests get ordered, how often, and when)? And do those habits decide where the model fails?

**Approach.** Learn each hospital's lab-ordering profile from eICU, replay patients' records as if another hospital had ordered the tests, and measure how far the model's risk scores and alarms move. Then check on hospitals the model never saw (Zigong, later AmsterdamUMCdb).

## Status

Step 1, ordering profiles: done on the open eICU demo. Next, the same script runs on the full eICU.

### First look (eICU demo: 46 hospitals with at least 15 stays, 861 stays)

- **Hospitals disagree most on lactate.** It has the highest coefficient of variation across hospitals (0.82). The 90th-percentile hospital orders it about 16× as often per patient-day as the 10th-percentile hospital. Routine labs (creatinine, potassium, WBC) differ only about 2×.
- **Lactate is also the strongest outcome signal without reading any value.** Patients who die get about 4× as many lactate tests per patient-day in the first 48 h (95% CI 2.6–6.0×). Blood gases (pH, paO2) about 2×.
- **Timing differs too.** Between 12% and 87% of a hospital's lab results arrive between 07:00 and 11:59 (morning batches).

Together: the test that best "predicts" death from ordering alone is also the one whose ordering differs most between hospitals. That is the shortcut this project tests in DeepEHR.

These are demo numbers (small, 56 deaths). The full-eICU run is the real result.

![ordering heatmap](results/eicu_demo/fig1_ordering_heatmap.png)
![died vs survived](results/eicu_demo/fig4_died_vs_survived.png)

## Setup (Windows, PowerShell)

```
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

## Run

```
python scripts/explore_eicu_ordering.py --eicu-root C:\EHR-data\<eicu folder> --out results/eicu_full
```

## Data rules

Raw data lives outside the repo (`C:\EHR-data`). Only aggregate tables and figures go into `results/`, with every hospital group at least `--min-stays` stays. Credentialed PhysioNet data (MIMIC-IV, eICU, Zigong) is never committed and never sent to online services, following PhysioNet's data use agreement and its guidance on LLMs.

## Layout

```
src/poh/eicu.py       load eICU into the standard stays/labs tables
src/poh/profiles.py   hospital ordering profiles, variation, clock time, outcome gap
scripts/              runnable analyses, one per step
tests/                pytest
results/              aggregate outputs only
```

## Step 2: pretrain DeepEHR on MIMIC-IV (one hospital)

DeepEHR's official weights are gated, so we pretrain its architecture with the authors' code on MIMIC-IV only. Every eICU hospital and Zigong are then truly unseen. `scripts/deepehr/pipeline.py` runs the whole chain (HarmoICU processing, vocabulary alignment to the official 226 event types, TRAIN-only normalisation, pretraining, embedding export, mortality head). It has been tested end to end on the MIMIC-IV demo.

```
git clone https://github.com/YXNTU/DeepEHR.git C:\code\third_party\DeepEHR
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r C:\code\third_party\DeepEHR\requirements.txt
python scripts/deepehr/pipeline.py --deepehr C:\code\third_party\DeepEHR --raw MIMIC4=C:\EHR-data\mimic-iv-3.1 --work C:\EHR-work\mimic4 --device cuda --epochs 30 --run-epochs 1
```
