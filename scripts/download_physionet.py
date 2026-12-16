"""Download PhysioNet datasets into POH_DATA_ROOT, outside the project folder.

Works on Windows without wget, and survives flaky connections:

* a dropped connection is retried, and the download continues where it stopped
  (HTTP Range), for as long as data keeps arriving;
* files that are already complete are skipped, so rerunning is always safe;
* each finished file is checked against PhysioNet's SHA256SUMS.txt;
* large files are fetched over several connections at once (--connections),
  which is much faster when PhysioNet limits the speed of each connection;
* large files the project does not use (e.g. the SQLite copy of the eICU demo)
  are skipped by default.

    python scripts/download_physionet.py eicu_demo mimic4_demo    # open, no login
    python scripts/download_physionet.py mimic4                   # credentialed
    python scripts/download_physionet.py eicu zigong

For credentialed datasets, sign in once with PhysioNet's official client:
`physionet login`. This script reuses that sign-in. Every file resumes from the
byte where its connection dropped and keeps retrying for as long as data
arrives, which matters when PhysioNet cuts transfers after a few MB.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from poh.config import DATASETS, check_outside_project, get_paths  # noqa: E402

BASE = "https://physionet.org/files/"
HREF = re.compile(r'href="([^"?#]+)"')

# What the project needs from each dataset: top-level folders/files to keep.
# None keeps everything. Override with --only / --all.
EICU_TABLES = [
    f"{t}.csv.gz"
    for t in (
        "patient",
        "hospital",
        "lab",
        "diagnosis",
        "apachePatientResult",  # APACHE IV predicted mortality (case-mix adjustment, analysis plan H4)
        "nurseCharting",
        "respiratoryCharting",
        "vitalPeriodic",
        "vitalAperiodic",
        "infusionDrug",
        "infusiondrug",
        "medication",
    )
]
DEFAULT_ONLY: dict[str, list[str] | None] = {
    "mimic4": ["hosp", "icu"],
    "mimic4_demo": ["hosp", "icu"],
    "eicu": EICU_TABLES,
    "eicu_demo": EICU_TABLES,
}
# Never needed: SQLite/database dumps duplicate the CSV files.
DEFAULT_EXCLUDE = ["sqlite", "*.sqlite3.gz", "*.db", "*.sql"]


def list_files(session: requests.Session, url: str, prefix: str = ""):
    """Yield (relative_path, url) for every file under a PhysioNet directory listing."""
    r = get_with_retry(session, url)
    for href in HREF.findall(r.text):
        if href.startswith(("/", "http", "..")) or href == "./":
            continue
        if href.endswith("/"):
            yield from list_files(session, urljoin(url, href), prefix + href)
        else:
            yield prefix + href, urljoin(url, href)


def get_with_retry(session: requests.Session, url: str, retries: int = 5) -> requests.Response:
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 401:
                raise SystemExit(
                    f"HTTP 401 for {url}: PhysioNet did not accept the login.\n"
                    "Check the username (not your email) and password by logging in at physionet.org,\n"
                    "Credentialed data goes through PhysioNet's client: run `physionet login` first."
                )
            if r.status_code == 403:
                raise SystemExit(
                    f"HTTP 403 for {url}: the login worked, but this account has no access to this dataset yet.\n"
                    "Open the dataset page on physionet.org while logged in: it lists what is still missing\n"
                    "(signed data use agreement, required training)."
                )
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt == retries:
                raise
            print(f"    connection problem ({e.__class__.__name__}), retrying in {2 * attempt}s")
            time.sleep(2 * attempt)
    raise RuntimeError("unreachable")


def remote_size(session: requests.Session, url: str) -> int | None:
    for attempt in range(3):
        try:
            r = session.head(url, timeout=60, allow_redirects=True)
            if r.ok and "Content-Length" in r.headers:
                return int(r.headers["Content-Length"])
            return None
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(2 * (attempt + 1))
    return None


def download(session: requests.Session, url: str, dest: Path, size: int | None, retries: int) -> None:
    """Download url to dest, resuming a partial .part file after any dropped connection."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    attempt = 0
    while attempt < retries:
        attempt += 1
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have == size:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with session.get(url, stream=True, timeout=(30, 120), headers=headers) as r:
                if r.status_code == 416:  # nothing left to send: the part file is complete or bad
                    part.unlink()
                    continue
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                done = have if mode == "ab" else 0
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if size:
                            print(f"\r    {done / 1e6:8.1f} / {size / 1e6:.1f} MB", end="", flush=True)
            if size is None or part.stat().st_size == size:
                break
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            if (part.stat().st_size if part.exists() else 0) > have:
                attempt = 0  # data arrived before the drop: keep resuming
            wait = min(60, 3 * max(attempt, 1))
            print(f"\n    connection dropped ({e.__class__.__name__}); resuming in {wait}s")
            time.sleep(wait)
    else:
        raise SystemExit(f"Gave up on {url} after {retries} attempts without progress. Rerun to continue.")
    print()
    part.replace(dest)


def download_segmented(session: requests.Session, url: str, dest: Path, size: int, retries: int, segments: int) -> None:
    """Download one large file as `segments` byte ranges in parallel, then join them.

    PhysioNet limits the speed of each connection, so several connections per
    file are much faster. Each segment resumes on its own after a dropped
    connection, and finished segments survive a rerun.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    bounds = [(i * size // segments, (i + 1) * size // segments - 1) for i in range(segments)]
    parts = [dest.with_name(f"{dest.name}.part{i}") for i in range(segments)]
    progress = [p.stat().st_size if p.exists() else 0 for p in parts]
    lock = threading.Lock()

    def fetch(i: int) -> None:
        start, end = bounds[i]
        want = end - start + 1
        attempt = 0
        while attempt < retries:
            attempt += 1
            have = parts[i].stat().st_size if parts[i].exists() else 0
            if have >= want:
                return
            try:
                headers = {"Range": f"bytes={start + have}-{end}"}
                with session.get(url, stream=True, timeout=(30, 120), headers=headers) as r:
                    if r.status_code != 206:
                        raise requests.ConnectionError(f"server ignored range request (HTTP {r.status_code})")
                    with open(parts[i], "ab") as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            f.write(chunk)
                            with lock:
                                progress[i] += len(chunk)
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                if (parts[i].stat().st_size if parts[i].exists() else 0) > have:
                    attempt = 0  # data arrived before the drop: keep resuming
                time.sleep(min(60, 3 * max(attempt, 1)))
        if (parts[i].stat().st_size if parts[i].exists() else 0) < want:
            raise SystemExit(f"Gave up on part {i} of {url} after {retries} attempts without progress. Rerun.")

    stop = threading.Event()

    def report() -> None:
        while not stop.wait(2):
            print(
                f"\r    {sum(progress) / 1e6:8.1f} / {size / 1e6:.1f} MB ({segments} connections)", end="", flush=True
            )

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        with ThreadPoolExecutor(segments) as pool:
            list(pool.map(fetch, range(segments)))
    finally:
        stop.set()
    print()
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while block := f.read(1 << 24):
                    out.write(block)
    if tmp.stat().st_size != size:
        tmp.unlink()
        raise SystemExit(f"Joined file has the wrong size for {url}. Rerun the command.")
    tmp.replace(dest)
    for p in parts:
        p.unlink()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_checksums(session: requests.Session, url: str) -> dict[str, str]:
    try:
        r = session.get(url + "SHA256SUMS.txt", timeout=60)
    except requests.RequestException:
        return {}
    if not r.ok:
        return {}
    sums = {}
    for line in r.text.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            sums[parts[1].lstrip("*").strip()] = parts[0].lower()
    return sums


def wanted(rel: str, only: list[str] | None, exclude: list[str]) -> bool:
    top = rel.split("/")[0]
    if only is not None and top not in only and rel not in only:
        return False
    return not any(top == pat or Path(rel).match(pat) for pat in exclude)


def login_session() -> requests.Session:
    """A requests session signed in with the login saved by `physionet login`.

    PhysioNet only accepts credentialed downloads from clients it recognises, so
    this borrows the official client's signed-in session and runs this script's
    resumable, multi-connection downloader on top of it.
    """
    try:
        from physionet.api.client import PhysioNetClient
    except ImportError as e:
        raise SystemExit("Install PhysioNet's client first:  pip install physionet   then:  physionet login") from e
    client = PhysioNetClient()
    if client.auth_method is None:
        raise SystemExit("Not signed in. Run `physionet login` first, then rerun this command.")
    client.session.headers["Accept"] = "*/*"
    return client.session


def official_client(name: str, only: list[str] | None, data_root: Path, retries: int = 20) -> None:
    """Download a credentialed dataset with PhysioNet's own `physionet` client."""
    import shutil
    import subprocess

    exe = shutil.which("physionet")
    if exe is None:
        raise SystemExit("Install PhysioNet's client first:  pip install physionet   then:  physionet login")
    slug, version, _ = DATASETS[name]
    cmd = [exe, "download", slug, "--version", version, "--output", str(data_root), "--jobs", "8"]
    for item in only or []:
        cmd += ["--include", item if "." in item else f"{item}/*"]
    print("[" + name + "] " + " ".join(cmd))
    # The client resumes and skips finished files, so after a timeout or dropped
    # connection we simply run it again, waiting longer each time.
    for attempt in range(1, retries + 1):
        if subprocess.run(cmd).returncode == 0:
            return
        wait = min(300, 30 * attempt)
        print(f"[{name}] download stopped with an error; retrying in {wait}s (attempt {attempt}/{retries})")
        time.sleep(wait)
    raise SystemExit(f"[{name}] still failing after {retries} attempts. Check your connection and rerun.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", choices=list(DATASETS))
    ap.add_argument("--only", nargs="+", help="only these top-level folders or files, e.g. hosp icu")
    ap.add_argument("--all", action="store_true", help="download everything, including skipped extras")
    ap.add_argument("--retries", type=int, default=30, help="resume attempts per file / restarts of the client")
    ap.add_argument("--connections", type=int, default=4, help="parallel connections for each large file")
    ap.add_argument(
        "--official-client", action="store_true", help="use `physionet download` instead of this resumable downloader"
    )
    ap.add_argument("--large-mb", type=float, default=50, help="files above this size use parallel connections")
    args = ap.parse_args()

    paths = get_paths()
    check_outside_project(paths)
    session = requests.Session()
    session.headers["User-Agent"] = "poh-downloader"
    if any(not DATASETS[d][2] for d in args.datasets) and not args.official_client:
        session = login_session()
    for name in args.datasets:
        slug, version, open_access = DATASETS[name]
        if not open_access and args.official_client:
            official_client(
                name, None if args.all else (args.only or DEFAULT_ONLY.get(name)), paths.data_root, args.retries
            )
            continue
        root = paths.dataset(name)
        base = f"{BASE}{slug}/{version}/"
        only = None if args.all else (args.only or DEFAULT_ONLY.get(name))
        exclude = [] if args.all else DEFAULT_EXCLUDE
        print(f"[{name}] {base} -> {root}")
        sums = load_checksums(session, base)
        n_new = n_skip = 0
        for rel, url in list_files(session, base):
            if not wanted(rel, only, exclude):
                continue
            dest = root / rel
            size = remote_size(session, url)
            if dest.exists() and (size is None or dest.stat().st_size == size):
                n_skip += 1
                continue
            print(f"  {rel}")
            if size and size > args.large_mb * 1e6 and args.connections > 1:
                download_segmented(session, url, dest, size, args.retries, args.connections)
            else:
                download(session, url, dest, size, args.retries)
            if rel in sums and sha256(dest) != sums[rel]:
                dest.unlink()
                raise SystemExit(f"Checksum mismatch for {rel}; deleted it. Rerun the command to fetch it again.")
            n_new += 1
        print(f"[{name}] done: {n_new} downloaded, {n_skip} already complete")


if __name__ == "__main__":
    main()
