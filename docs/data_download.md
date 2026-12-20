# Downloading the data

All data goes to `POH_DATA_ROOT` (default `C:\EHR-data`), never into the project folder.

## Recommended: the project's downloader

Credentialed datasets (MIMIC-IV, eICU, Zigong) go through PhysioNet's official client, which handles your login. Sign in once:

```
physionet login
```

It opens your browser; approve the code it shows. Then:

```
python scripts\download_physionet.py mimic4
python scripts\download_physionet.py eicu zigong
```

The script reuses that sign-in with its own downloader: every file continues from the byte where its connection dropped and keeps retrying for as long as data arrives, large files use several connections (`--connections 4`), and finished files are checked against PhysioNet's checksums. It only fetches what the project uses (`hosp/` and `icu/` for MIMIC-IV; the 10 tables DeepEHR's eICU processor reads for eICU). Files land in `C:\EHR-data\mimiciv\3.1` and so on.

`--official-client` switches to PhysioNet's own `physionet download` instead.

Open demos (`eicu_demo`, `mimic4_demo`) are downloaded by the script itself, with resume after dropped connections.

## Faster: Google BigQuery (free, no credit card)

PhysioNet serves credentialed files from its own servers, which can be very slow for multi-GB files. It also hosts MIMIC-IV and eICU on Google BigQuery, where they download much faster. `scripts\download_bigquery.py` copies the tables into the same folders as a normal download.

One-time setup:

1. PhysioNet → Settings → **Emails**: add and verify a Google (Gmail) address.
2. On the [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/) and [eICU](https://physionet.org/content/eicu-crd/2.0/) pages, under **Files**: *Request access using Google BigQuery*.
3. Open [BigQuery](https://console.cloud.google.com/bigquery) with that Google account and create a project. This is the free BigQuery sandbox; no billing account is needed. Note the **project ID**.
4. `pip install -e ".[bigquery]"`

Then (stop any PhysioNet download of the same dataset first):

```
python scripts\download_bigquery.py mimic4 --project YOUR_PROJECT_ID --list
python scripts\download_bigquery.py mimic4 --project YOUR_PROJECT_ID --replace-existing
python scripts\download_bigquery.py eicu --project YOUR_PROJECT_ID --only nurseCharting vitalPeriodic apachePatientResult
```

The first run opens your browser once to sign in to Google. `--list` shows the tables and sizes without downloading. Each table is written to a temporary file and kept only if its row count matches BigQuery's; finished tables are recorded in `_bigquery_manifest.json` and skipped on rerun. Files that already exist from a PhysioNet download are kept unless you name them with `--only`, or pass `--replace-existing` (replaces files this script did not write, such as half-finished PhysioNet downloads, and keeps its own finished ones). `--overwrite` replaces everything. The tables are read without running queries, so the sandbox's monthly query allowance is not used.

## Alternative: AWS

The MIMIC-IV page offers AWS command-line access for credentialed users.

1. Create an AWS account and install the [AWS CLI for Windows](https://aws.amazon.com/cli/). Run `aws configure` with an access key from your AWS account.
2. On PhysioNet, open [Settings → Cloud](https://physionet.org/settings/cloud/) and add your AWS account ID.
3. Reload the [MIMIC-IV 3.1 page](https://physionet.org/content/mimiciv/3.1/). Under **Files** it then shows an `aws s3 sync` command with the dataset's S3 address. Copy that address and limit the copy to the two folders we use:

```
aws s3 sync S3_ADDRESS_FROM_THE_PAGE C:\EHR-data\mimiciv\3.1 --exclude "*" --include "hosp/*" --include "icu/*"
```

If AWS answers with a billing or "requester pays" error, add `--request-payer requester`. Downloading about 10 GB out of AWS costs roughly a dollar.

Check what was found with `python -m poh.config`.
