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
