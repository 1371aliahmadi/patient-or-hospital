import gzip

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from poh.eicu import hospital_covariates
from poh.profiles import distance_to_source, profile_distance
from poh.transfer import alarm_table, auroc, eligible_sites, home_threshold, hospital_metrics


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.round(rng.random(300) + 0.3 * y, 1)  # rounding creates ties
    assert auroc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert np.isnan(auroc(np.zeros(5), np.arange(5)))


@pytest.fixture
def stays():
    rng = np.random.default_rng(0)
    rows = []
    for site, n, signal in [(1, 400, 2.0), (2, 400, 0.0), (3, 30, 1.0)]:
        y = rng.random(n) < 0.15
        score = rng.normal(signal * y, 1.0)
        rows.append(pd.DataFrame({"site": site, "y": y.astype(int), "p": 1 / (1 + np.exp(-(score - 2)))}))
    return pd.concat(rows, ignore_index=True)


def test_hospital_metrics(stays):
    m = hospital_metrics(stays, n_boot=200, seed=0)
    assert list(m.index) == [1, 2, 3]
    assert m.loc[1, "auroc"] > 0.8 and abs(m.loc[2, "auroc"] - 0.5) < 0.1
    assert m.loc[1, "auroc_ci_low"] < m.loc[1, "auroc"] < m.loc[1, "auroc_ci_high"]
    assert 0 < m.loc[1, "auroc_se"] < 0.05
    g = stays[stays["site"] == 2]
    assert m.loc[2, "calibration_in_the_large"] == pytest.approx(g["y"].mean() - g["p"].mean())
    assert hospital_metrics(stays, n_boot=50, seed=0).equals(hospital_metrics(stays, n_boot=50, seed=0))


def test_eligible_sites_needs_stays_and_deaths(stays):
    m = hospital_metrics(stays, n_boot=10)
    assert list(eligible_sites(m, min_stays=100, min_deaths=10)) == [1, 2]


def test_alarm_table(stays):
    home = stays.loc[stays["site"] == 1, "p"]
    thr = home_threshold(home, 0.10)
    a = alarm_table(stays, thr, 0.10)
    assert a.loc[1, "flagged_share_home"] == pytest.approx(0.10, abs=0.01)
    for s in a.index:  # the local threshold always meets the budget
        assert a.loc[s, "flagged_share_local"] == pytest.approx(0.10, abs=0.04)
    assert a.loc[2, "flagged_share_home"] < a.loc[1, "flagged_share_home"]


def test_distance_to_source_matches_pairwise_and_skips_labs_source_never_orders():
    prof = pd.DataFrame({"a": [1.0, 2.0], "b": [0.5, 0.5], "c": [3.0, 0.0]}, index=["h1", "h2"])
    src = pd.Series({"a": 1.0, "b": 1.0, "c": 0.0})
    d = distance_to_source(src, prof)
    both = pd.concat([src[["a", "b"]].to_frame("S").T, prof[["a", "b"]]])
    expected = profile_distance(both)["S"].drop("S")
    assert d.round(12).equals(expected.round(12).rename("ordering_distance"))


def _gz(path, text):
    with gzip.open(path, "wt") as f:
        f.write(text)


def test_hospital_covariates(tmp_path):
    _gz(
        tmp_path / "patient.csv.gz",
        "patientunitstayid,hospitalid,age\n1,10,50\n2,10,> 89\n3,20,40\n4,20,60\n5,20,30\n",
    )
    _gz(
        tmp_path / "apachePatientResult.csv.gz",
        "patientunitstayid,apacheversion,predictedhospitalmortality\n"
        "1,IV,0.2\n1,IVa,0.9\n2,IV,0.4\n3,IV,-1\n4,IV,0.1\n5,IV,0.3\n",
    )
    _gz(
        tmp_path / "hospital.csv.gz",
        "hospitalid,numbedscategory,teachingstatus,region\n10,>= 500,true,West\n20,,false,\n",
    )
    c = hospital_covariates(tmp_path, [1, 2, 3, 4])  # stay 5 is not in the cohort
    assert c.loc[10, "apache_pred_mortality"] == pytest.approx(0.3)  # IV rows only
    assert c.loc[20, "apache_pred_mortality"] == pytest.approx(0.1)  # -1 is missing
    assert c.loc[10, "median_age"] == 70 and c.loc[20, "median_age"] == 50
    assert c.loc[10, "beds"] == 4 and np.isnan(c.loc[20, "beds"])
    assert c.loc[10, "teaching"] == 1.0 and c.loc[20, "teaching"] == 0.0


def test_deepehr_lab_map_and_eicu_orders(tmp_path):
    from poh.eicu import deepehr_lab_map
    from poh.harmo import load_eicu_orders

    mapping = tmp_path / "Mapping_observation.csv"
    mapping.write_text(
        "UMLS_Name,eICU_IDs\n"
        "Bilirubin,lab:direct bilirubin|lab:total bilirubin\n"
        "Arterial Partial Pressure of Oxygen,lab:paO2\n"
        "Heart Rate,vitalPeriodic:heartrate\n"
    )
    m = deepehr_lab_map(mapping, ("Bilirubin", "Arterial Partial Pressure of Oxygen"))
    assert m == {
        "direct bilirubin": "Bilirubin",
        "total bilirubin": "Bilirubin",
        "paO2": "Arterial Partial Pressure of Oxygen",
    }
    raw = tmp_path / "raw"
    raw.mkdir()
    _gz(
        raw / "lab.csv.gz",
        "patientunitstayid,labname,labresultoffset\n"
        "7,paO2,60\n7,total bilirubin,120\n7,direct bilirubin,120\n7,sodium,30\n",
    )
    st = tmp_path / "eICU"
    (st / "Audit").mkdir(parents=True)
    pd.DataFrame({"STAY": ["eICU_7"], "HOSPITAL_ID": [5], "LOS_HOURS": [40.0], "IN_HOSPITAL_MORTALITY": [0]}).to_csv(
        st / "Audit" / "cohort_metadata_NOT_INPUT.csv", index=False
    )
    stays, labs = load_eicu_orders(st, raw, mapping, labs=("Bilirubin", "Arterial Partial Pressure of Oxygen"))
    assert stays["site"].tolist() == [5]
    assert sorted(labs["lab"]) == ["Arterial Partial Pressure of Oxygen", "Bilirubin"]  # same-time bilirubins once
    assert set(labs["stay_id"]) == {"eICU_7"}
