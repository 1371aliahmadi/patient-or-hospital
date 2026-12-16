# Downloading the data

All data goes to `POH_DATA_ROOT` (default `C:\EHR-data`), never into the project folder.

## Recommended: the project's downloader

```
python scripts\download_physionet.py mimic4 --user YOUR_USERNAME
python scripts\download_physionet.py eicu zigong --user YOUR_USERNAME
```

Why it is faster and safer than the ZIP or wget:

- **Parallel connections.** PhysioNet limits the speed of each connection. Files over 50 MB are fetched as 8 byte ranges at once (`--connections 8`). In a test on the eICU demo this was about 5–6× faster than one connection. Try `--connections 16` if it is still slow.
- **Only what the project uses.** `hosp/` and `icu/` for MIMIC-IV, and the 10 tables DeepEHR's eICU processor reads for eICU. No SQLite copies.
- **Resumes.** Dropped connections are retried and continue where they stopped. Stop it any time (Ctrl+C) and rerun the same command; finished files and finished pieces are kept.
- **Checked.** Every file is compared with PhysioNet's SHA256SUMS.txt.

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
