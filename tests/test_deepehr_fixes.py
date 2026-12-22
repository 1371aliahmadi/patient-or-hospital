import pytest

from poh.deepehr_fixes import MARK, fix_embedding_export

SNIPPET = (
    "    finally:\n"
    "        for st in state.values():\n"
    "            st['writer'].close()\n"
    "            if st['mm'] is not None:\n"
    "                st['mm'].flush()\n"
    "                del st['mm']\n"
    "\n"
    "    if not completed:\n"
)


@pytest.mark.parametrize("nl", ["\n", "\r\n"])
def test_fix_is_applied_once_and_keeps_line_endings(tmp_path, nl):
    f = tmp_path / "DeepEHR" / "embedding_export.py"
    f.parent.mkdir()
    f.write_bytes(SNIPPET.replace("\n", nl).encode())
    assert fix_embedding_export(tmp_path) is True
    assert fix_embedding_export(tmp_path) is False
    text = f.read_bytes().decode()
    assert text.count(MARK) == 1
    assert f"del st['mm']{nl}        mm = None  {MARK}{nl}" in text


def test_unexpected_code_is_not_touched(tmp_path):
    f = tmp_path / "DeepEHR" / "embedding_export.py"
    f.parent.mkdir()
    f.write_text("print('other version')\n")
    with pytest.raises(RuntimeError):
        fix_embedding_export(tmp_path)
    assert f.read_text() == "print('other version')\n"


def test_pao2_unit_fix_on_the_real_mapping(tmp_path):
    import importlib.util
    import shutil
    from pathlib import Path

    from poh.deepehr_fixes import fix_pao2_unit

    src = Path(__file__).resolve().parents[1] / "third_party" / "DeepEHR" / "HarmoICU" / "mapping"
    if not (src / "unified_feature_config.py").exists():
        pytest.skip("DeepEHR submodule not checked out (git submodule update --init)")
    dst = tmp_path / "HarmoICU" / "mapping"
    dst.mkdir(parents=True)
    shutil.copy(src / "unified_feature_config.py", dst / "unified_feature_config.py")
    fix_pao2_unit(tmp_path)  # changes the copy, or finds it already fixed
    assert fix_pao2_unit(tmp_path) is False
    spec = importlib.util.spec_from_file_location("cfg", dst / "unified_feature_config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    found = [v for v in vars(mod).values() if isinstance(v, dict) and "Arterial Partial Pressure of Oxygen" in v]
    assert found and found[0]["Arterial Partial Pressure of Oxygen"]["unit_conversions"] == {"mmHg": 1.0, "mm Hg": 1.0}
