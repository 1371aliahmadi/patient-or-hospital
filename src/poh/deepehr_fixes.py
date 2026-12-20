"""Small fixes to the pinned DeepEHR code so it runs on Windows.

They change no computation. Each fix is applied in place to the submodule
checkout, only once, and is marked with a '# poh:' comment so it is easy to find.

1. Embedding export keeps the last split's memory-mapped .npy file open through a
   local variable. Windows cannot rename a folder that holds an open file, so
   export stops with "PermissionError: [WinError 5] Access is denied" at
   '.embeddings_writing' -> 'embeddings'. The fix drops that reference.
2. HarmoICU accepts only the unit 'mmHg' for paO2, but eICU writes 'mm Hg', so
   every eICU paO2 result is dropped (data check, 20 Dec 2026). The fix adds that
   spelling. MIMIC-IV writes 'mmHg', so its build is unchanged.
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


UNIT_MARK = "# poh: eICU writes the unit with a space"
PAO2_BLOCK = (
    "    'Arterial Partial Pressure of Oxygen': {{{nl}"
    "        'feature_type': 'numeric',{nl}"
    "        'standard_unit': 'mmHg',{nl}"
    "        'unit_conversions': {{{nl}"
    "            'mmHg': 1.0,{nl}"
)


def fix_pao2_unit(deepehr: Path) -> bool:
    """Apply fix 2. Returns True if the file was changed, False if already fixed."""
    path = Path(deepehr) / "HarmoICU" / "mapping" / "unified_feature_config.py"
    raw = path.read_bytes().decode("utf-8")
    if UNIT_MARK in raw:
        return False
    nl = "\r\n" if "\r\n" in raw else "\n"
    old = PAO2_BLOCK.format(nl=nl)
    if raw.count(old) != 1:
        raise RuntimeError(f"{path}: paO2 unit block not found as expected; HarmoICU mapping changed?")
    path.write_bytes(raw.replace(old, old + f"            'mm Hg': 1.0,  {UNIT_MARK}{nl}").encode("utf-8"))
    return True


def apply_all(deepehr: Path) -> None:
    if fix_embedding_export(deepehr):
        print("[fixes] DeepEHR embedding export: release memmap before folder rename (Windows)", flush=True)
    if fix_pao2_unit(deepehr):
        print("[fixes] HarmoICU paO2: accept eICU unit 'mm Hg'", flush=True)
