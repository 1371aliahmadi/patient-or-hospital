"""Download PhysioNet datasets into POH_DATA_ROOT, outside the project folder.

Works on Windows without wget. Resumes: files that already exist with the right
size are skipped, so rerun it after an interruption.

    python scripts/download_physionet.py eicu_demo mimic4_demo          # open, no login
    python scripts/download_physionet.py mimic4 --only hosp icu         # asks for your PhysioNet password
    python scripts/download_physionet.py eicu zigong

Your password is read with getpass and sent only to physionet.org.
"""

from __future__ import annotations

import argparse
import getpass
import re
import sys
from pathlib import Path
from urllib.parse import urljoin

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from poh.config import DATASETS, check_outside_project, get_paths  # noqa: E402

BASE = "https://physionet.org/files/"
HREF = re.compile(r'href="([^"?#]+)"')


def list_files(session: requests.Session, url: str, prefix: str = ""):
    """Yield (relative_path, url) for every file under a PhysioNet directory listing."""
    r = session.get(url, timeout=60)
    r.raise_for_status()
    for href in HREF.findall(r.text):
        if href.startswith(("/", "http", "..")) or href == "./":
            continue
        if href.endswith("/"):
            yield from list_files(session, urljoin(url, href), prefix + href)
        else:
            yield prefix + href, urljoin(url, href)


def remote_size(session: requests.Session, url: str) -> int | None:
    r = session.head(url, timeout=60, allow_redirects=True)
    return int(r.headers["Content-Length"]) if r.ok and "Content-Length" in r.headers else None


def download(session: requests.Session, url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r    {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", choices=list(DATASETS))
    ap.add_argument("--user", help="PhysioNet username (needed for credentialed datasets)")
    ap.add_argument("--only", nargs="+", help="only these top-level folders or files, e.g. hosp icu")
    args = ap.parse_args()

    paths = get_paths()
    check_outside_project(paths)
    session = requests.Session()
    session.headers["User-Agent"] = "poh-downloader"
    if any(not DATASETS[d][2] for d in args.datasets):
        user = args.user or input("PhysioNet username: ")
        session.auth = (user, getpass.getpass("PhysioNet password: "))

    for name in args.datasets:
        slug, version, _ = DATASETS[name]
        root = paths.dataset(name)
        print(f"[{name}] {BASE}{slug}/{version}/ -> {root}")
        for rel, url in list_files(session, f"{BASE}{slug}/{version}/"):
            if args.only and rel.split("/")[0] not in args.only:
                continue
            dest = root / rel
            size = remote_size(session, url)
            if dest.exists() and size is not None and dest.stat().st_size == size:
                continue
            print(f"  {rel}")
            download(session, url, dest)
        print(f"[{name}] done")


if __name__ == "__main__":
    main()
