import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from poh.baselines import GridScaler, hourly_grid, load_events, obs_event_ids, summary_features


def _dataset(tmp_path):
    d = tmp_path / "dataset"
    (d / "INPUT" / "events").mkdir(parents=True)
    pd.DataFrame({"EVENT_ID": [1, 2, 3], "TYPE": ["OBS", "OBS", "MED"], "NAME": ["a", "b", "c"], "UNIT": ""}).to_csv(
        d / "INPUT" / "event_types.csv", index=False
    )
    ev = pd.DataFrame(
        {
            "SAMPLE_ID": [10, 10, 10, 10, 11],
            "HOURS": [0.5, 3.2, 3.7, 5.0, 47.9],
            "EVENT_ID": [1, 1, 1, 3, 2],
            "VALUE": [1.0, 3.0, 5.0, 9.0, 7.0],
        }
    )
    pq.write_table(pa.Table.from_pandas(ev, preserve_index=False), d / "INPUT" / "events" / "part-0000.parquet")
    pd.DataFrame({"SAMPLE_ID": [10, 11, 12], "EVENT_SHARD": "INPUT/events/part-0000.parquet"}).to_csv(
        d / "train_test.csv", index=False
    )
    return d


def test_summary_features(tmp_path):
    d = _dataset(tmp_path)
    obs = obs_event_ids(d)
    assert obs == [1, 2]
    ev = load_events(d, [10, 11, 12], obs)
    assert set(ev["EVENT_ID"]) == {1, 2}  # medication dropped
    X = summary_features(ev, [10, 11, 12], obs)
    assert (
        X.loc[10, "count_1"] == 3 and X.loc[10, "min_1"] == 1 and X.loc[10, "max_1"] == 5 and X.loc[10, "last_1"] == 5
    )
    assert X.loc[12, "count_1"] == 0 and np.isnan(X.loc[12, "last_2"])  # never measured


def test_hourly_grid_carries_values_forward_and_marks_measurements(tmp_path):
    d = _dataset(tmp_path)
    obs = obs_event_ids(d)
    ev = load_events(d, [10, 11, 12], obs)
    sc = GridScaler(obs).fit(ev)  # type 1: median 3, IQR 2
    G = hourly_grid(ev, [10, 11, 12], sc).astype(np.float32)
    assert G.shape == (3, 48, 4)
    v, m = G[0, :, 0], G[0, :, 2]
    assert v[0] == -1.0 and v[1] == -1.0  # (1 - 3) / 2, carried forward
    assert v[3] == 0.5 and v[47] == 0.5  # hour 3: mean of 3 and 5 is 4 -> (4 - 3) / 2, then carried forward
    assert m[0] == 1 and m[1] == 0 and m[3] == 1 and m.sum() == 2  # measured at hours 0 and 3 only
    assert (G[2] == 0).all()  # stay 12: nothing measured
    assert G[1, 47, 3] == 1  # stay 11: type 2 measured in hour 47
