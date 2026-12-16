import pytest

from poh.config import check_outside_project, get_paths, project_root


def test_paths_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("POH_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("POH_WORK_ROOT", raising=False)
    p = get_paths()
    assert p.data_root == tmp_path
    assert p.work_root == tmp_path / "work"
    assert p.dataset("mimic4") == tmp_path / "mimiciv" / "3.1"


def test_data_inside_project_is_refused(monkeypatch):
    monkeypatch.setenv("POH_DATA_ROOT", str(project_root() / "data"))
    with pytest.raises(RuntimeError):
        check_outside_project(get_paths())


def test_flat_layout_from_official_client(monkeypatch, tmp_path):
    (tmp_path / "mimiciv-3.1").mkdir()
    monkeypatch.setenv("POH_DATA_ROOT", str(tmp_path))
    assert get_paths().dataset("mimic4") == tmp_path / "mimiciv-3.1"
