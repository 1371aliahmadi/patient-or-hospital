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
