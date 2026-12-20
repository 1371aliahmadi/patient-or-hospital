"""Small fixes to the pinned DeepEHR code so it runs on Windows.

They change no computation. Each fix is applied in place to the submodule
checkout, only once, and is marked with a '# poh:' comment so it is easy to find.

1. Embedding export keeps the last split's memory-mapped .npy file open through a
   local variable. Windows cannot rename a folder that holds an open file, so
   export stops with "PermissionError: [WinError 5] Access is denied" at
   '.embeddings_writing' -> 'embeddings'. The fix drops that reference.
"""

from __future__ import annotations

from pathlib import Path

MARK = "# poh: release the last memmap so Windows can rename the folder"
TARGET = "                del st['mm']"


def fix_embedding_export(deepehr: Path) -> bool:
    """Apply fix 1. Returns True if the file was changed, False if already fixed."""
    path = Path(deepehr) / "DeepEHR" / "embedding_export.py"
    raw = path.read_bytes().decode("utf-8")
    if MARK in raw:
        return False
    nl = "\r\n" if "\r\n" in raw else "\n"
    old = TARGET + nl
    if raw.count(old) != 1:
        raise RuntimeError(f"{path}: expected exactly one line '{TARGET.strip()}'; DeepEHR code changed?")
    path.write_bytes(raw.replace(old, old + f"        mm = None  {MARK}{nl}").encode("utf-8"))
    return True


def apply_all(deepehr: Path) -> None:
    if fix_embedding_export(deepehr):
        print("[fixes] DeepEHR embedding export: release memmap before folder rename (Windows)", flush=True)
