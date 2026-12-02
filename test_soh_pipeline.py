"""Automated checks for the SOH pipeline. Run:  python3 -m pytest -q test_soh_pipeline.py
Set SOH_DATA=<folder with the NASA .mat files> to also run the data checks."""
import os
import numpy as np, pandas as pd, pytest
import soh_pipeline as sp

DATA = os.environ.get("SOH_DATA")


def test_total_discharge_time_is_not_a_feature():
    # total discharge time nearly equals capacity at constant current, so it would leak the target
    banned = {"duration", "total_time", "discharge_time", "capacity", "soh"}
    assert not banned & set(sp.FEATS)


def test_first_below_returns_first_crossing_time():
    t = np.array([0, 10, 20, 30]); v = np.array([4.0, 3.9, 3.7, 3.6])
    assert sp.first_below(t, v, 3.8) == 20.0


def test_first_below_is_nan_when_never_below():
    assert np.isnan(sp.first_below(np.array([0, 1]), np.array([4.0, 3.9]), 3.0))


def test_forward_split_never_trains_on_the_future():
    d = pd.DataFrame({"cycle": [5, 1, 4, 2, 3, 6, 7, 8, 9, 10]})  # deliberately shuffled
    tr, te = sp.forward_split(d, 0.6)
    assert tr.cycle.max() < te.cycle.min()
    assert len(tr) == 6 and len(te) == 4
    assert set(tr.cycle).isdisjoint(te.cycle)


def test_trend_gpr_gives_positive_uncertainty_and_right_shape():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, len(sp.FEATS))); y = 90 + 3 * X[:, 0] + rng.normal(0, .1, 40)
    mu, sd = sp.TrendGPR().fit(X[:30], y[:30]).predict(X[30:])
    assert mu.shape == (10,) and sd.shape == (10,) and (sd > 0).all()


@pytest.mark.skipif(not DATA, reason="set SOH_DATA to the folder with the .mat files")
@pytest.mark.parametrize("cell", sp.CELLS)
def test_soh_starts_at_100_and_cycles_are_sequential(cell):
    df = sp.load_cell(DATA, cell)
    assert df.soh.iloc[0] == pytest.approx(100.0)
    assert list(df.cycle) == list(range(1, len(df) + 1))
    assert df.soh.min() > 40 and df.soh.max() <= 110
