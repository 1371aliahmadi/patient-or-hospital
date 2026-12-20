# Setup

Tested on Windows with Anaconda Prompt. On Linux or macOS use `/` in paths and `export` instead of `setx`.

## Environment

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

`physionet login` (PhysioNet's official client, installed with the project) opens your browser once to sign in. Downloads resume after interruptions: rerun the same command. For large tables, the BigQuery route is much faster: see [data_download.md](data_download.md).

