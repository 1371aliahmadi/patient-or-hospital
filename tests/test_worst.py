import numpy as np
import pandas as pd
import pytest

from poh.stress import removal_ratios
from poh.worst import EPS_PER_DAY, expected_improvement, mix_profiles, search_worst


def test_mixture_is_geometric_and_ends_at_the_hospitals():
    prof = pd.DataFrame({"lactate": [0.04 - EPS_PER_DAY, 0.16 - EPS_PER_DAY], "creatinine": [1.0, 1.0]})
    mid = mix_profiles(np.array([0.5, 0.5]), prof)
    assert mid["lactate"] == pytest.approx(0.08 - EPS_PER_DAY)  # sqrt(0.04 * 0.16)
    assert mid["creatinine"] == pytest.approx(1.0)
    assert np.allclose(mix_profiles(np.array([1.0, 0.0]), prof), prof.iloc[0])
    with pytest.raises(ValueError):
        mix_profiles(np.array([0.7, 0.7]), prof)


def test_expected_improvement_prefers_high_mean_and_high_uncertainty():
    ei = expected_improvement(np.array([0.0, 1.0, 0.0]), np.array([0.1, 0.1, 1.0]), best=0.5)
    assert ei[1] > ei[0] and ei[2] > ei[0]


def test_search_finds_interior_worst_shift_on_a_fake_model():
    """Fake model: risk moves most when lactate and pH are cut together, which no single hospital does."""
    rng = np.random.default_rng(3)
    labs = ["lactate", "ph", "creatinine", "sodium"]
    k = 8
    prof = pd.DataFrame(rng.uniform(1.0, 3.0, size=(k, 4)), columns=labs)
    prof[["lactate", "ph"]] = rng.uniform(2.5, 4.0, size=(k, 2))  # no hospital cuts lactate or pH ...
    prof.iloc[0, 0], prof.iloc[1, 1] = 0.02, 0.02  # ... except 0 (lactate) and 1 (pH)
    source = pd.Series(2.0, index=labs)

    def objective(w):
        r = removal_ratios(mix_profiles(w, prof), source)
        removed = 1 - r
        return float(removed["lactate"] * removed["ph"] * 4 + 0.1 * removed.sum())

    vertices = [(np.eye(k)[i], objective(np.eye(k)[i])) for i in range(k)]
    best_w, best_v, hist = search_worst(objective, k, n_eval=40, known=vertices, seed=0)
    assert len(hist) == k + 40
    assert best_v > 3 * max(v for _, v in vertices)  # a mixture beats every single hospital
    assert best_w[:2].sum() > 0.6  # and it mixes the two hospitals that cut lactate and pH
