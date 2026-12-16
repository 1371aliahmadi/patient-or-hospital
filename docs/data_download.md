# Downloading the data

All data goes to `POH_DATA_ROOT` (default `C:\EHR-data`), never into the project folder.

## Route 1: direct from PhysioNet (simple, can be slow)

```
python scripts\download_physionet.py eicu_demo mimic4_demo
python scripts\download_physionet.py mimic4 --user YOUR_USERNAME
python scripts\download_physionet.py eicu zigong --user YOUR_USERNAME
```

The script resumes after dropped connections and skips finished files, so you can stop it (Ctrl+C) and rerun the same command later. It only fetches what the project uses: `hosp/` and `icu/` for MIMIC-IV, and the 10 tables DeepEHR's eICU processor reads for eICU.

## Route 2: Google Cloud Storage (much faster for MIMIC-IV and eICU)

PhysioNet mirrors credentialed datasets to Google Cloud for credentialed users.

1. On PhysioNet, open your profile **Settings → Cloud** and add the Google account (Gmail) you will use.
2. On the [MIMIC-IV 3.1 page](https://physionet.org/content/mimiciv/3.1/), scroll to **Files** and click **"Request access to the files using Google Cloud Storage Browser"**. Do the same on the [eICU-CRD 2.0 page](https://physionet.org/content/eicu-crd/2.0/). Access is granted within minutes; the page then links the bucket.
3. Install the [Google Cloud CLI for Windows](https://cloud.google.com/sdk/docs/install) and run `gcloud auth login` with that same Google account.
4. Copy only what the project needs, using the bucket name the PhysioNet page shows (normally `mimiciv-3.1.physionet.org` and `eicu-crd-2.0.physionet.org`):

```
gcloud storage cp -r gs://mimiciv-3.1.physionet.org/hosp gs://mimiciv-3.1.physionet.org/icu C:\EHR-data\mimiciv\3.1\
gcloud storage cp gs://eicu-crd-2.0.physionet.org/patient.csv.gz gs://eicu-crd-2.0.physionet.org/hospital.csv.gz gs://eicu-crd-2.0.physionet.org/lab.csv.gz gs://eicu-crd-2.0.physionet.org/diagnosis.csv.gz gs://eicu-crd-2.0.physionet.org/nurseCharting.csv.gz gs://eicu-crd-2.0.physionet.org/respiratoryCharting.csv.gz gs://eicu-crd-2.0.physionet.org/vitalPeriodic.csv.gz gs://eicu-crd-2.0.physionet.org/vitalAperiodic.csv.gz gs://eicu-crd-2.0.physionet.org/infusionDrug.csv.gz gs://eicu-crd-2.0.physionet.org/medication.csv.gz C:\EHR-data\eicu-crd\2.0\
```

If the copy fails with a "requester pays" or billing error, create a Google Cloud project (the free trial credit covers it) and add `--billing-project=YOUR_PROJECT_ID`. Downloading ~10 GB out of Google Cloud costs roughly a dollar.

Zigong is small: Route 1 is fine.

Check what was found with `python -m poh.config`.
