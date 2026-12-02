"""State-of-health (SOH) estimation on the NASA Li-ion battery aging data
(cells B0005, B0006, B0007, B0018) with Gaussian Process Regression.

Run:  python3 -I soh_pipeline.py <path-to-folder-with-mat-files> <output-folder>

Design choices (kept simple on purpose):
* SOH = discharge capacity / first-cycle discharge capacity, per cell.
* Features come from a PARTIAL window of each discharge curve. Total discharge time is
  deliberately NOT used: at constant current it is almost the same quantity as capacity,
  so using it would leak the answer.
* Two validation schemes, both leakage-aware:
    1. leave-one-cell-out  (train on 3 cells, test on the 4th)
    2. forward-in-time per cell (train on first 60% of cycles, test on the last 40%)
* Every GPR is compared against simple baselines.
"""
import sys, json, warnings
import numpy as np, pandas as pd
import scipy.io as sio
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
CELLS = ["B0005", "B0006", "B0007", "B0018"]
FEATS = ["t_to_3p8V", "t_to_3p5V", "mean_temp", "max_temp", "v_at_600s"]


def first_below(t, v, thr):
    idx = np.where(v < thr)[0]
    return float(t[idx[0]]) if len(idx) else np.nan


def load_cell(folder, name):
    m = sio.loadmat(f"{folder}/{name}.mat", simplify_cells=True)[name]["cycle"]
    rows, k = [], 0
    for c in m:
        if c["type"] != "discharge":
            continue
        k += 1
        d = c["data"]
        t, v, T = map(np.asarray, (d["Time"], d["Voltage_measured"], d["Temperature_measured"]))
        rows.append(dict(
            cell=name, cycle=k, capacity=float(d["Capacity"]),
            t_to_3p8V=first_below(t, v, 3.8), t_to_3p5V=first_below(t, v, 3.5),
            mean_temp=float(T.mean()), max_temp=float(T.max()),
            v_at_600s=float(np.interp(600, t, v)),
        ))
    df = pd.DataFrame(rows)
    df["soh"] = df["capacity"] / df["capacity"].iloc[0] * 100.0
    return df


def forward_split(d, frac=0.6):
    """Train on the first `frac` of a cell's cycles, test on the rest (never the other way round)."""
    d = d.sort_values("cycle")
    n = int(len(d) * frac)
    return d.iloc[:n], d.iloc[n:]


def gpr():
    k = C(1.0) * RBF(length_scale=np.ones(len(FEATS))) + WhiteKernel(0.1)
    return make_pipeline(StandardScaler(),
                         GaussianProcessRegressor(kernel=k, normalize_y=True,
                                                  n_restarts_optimizer=2, random_state=0))


class TrendGPR:
    """Ridge trend (extrapolates) + GPR on the residuals (captures non-linearity, gives uncertainty)."""
    def __init__(self):
        self.sc = StandardScaler(); self.lin = Ridge(1.0)
        k = C(1.0) * RBF(length_scale=np.ones(len(FEATS))) + WhiteKernel(0.01)
        self.gp = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=2, random_state=0)
    def fit(self, X, y):
        Z = self.sc.fit_transform(X); self.lin.fit(Z, y)
        self.gp.fit(Z, y - self.lin.predict(Z)); return self
    def predict(self, X):
        Z = self.sc.transform(X); r, sd = self.gp.predict(Z, return_std=True)
        return self.lin.predict(Z) + r, sd


def gpr_predict(model, X):
    sc, g = model.steps[0][1], model.steps[1][1]
    mu, sd = g.predict(sc.transform(X), return_std=True)
    return mu, sd


def metrics(y, p, sd=None):
    out = dict(rmse=float(np.sqrt(np.mean((y - p) ** 2))), mae=float(np.mean(np.abs(y - p))))
    if sd is not None:
        out["cov95"] = float(np.mean(np.abs(y - p) <= 1.96 * sd))
    return out


def main(folder, out):
    df = pd.concat([load_cell(folder, c) for c in CELLS], ignore_index=True)
    df = df.dropna(subset=FEATS).reset_index(drop=True)
    df.to_csv(f"{out}/soh_table.csv", index=False)
    results, preds = [], []

    # ---- 1. leave-one-cell-out ----
    for test in CELLS:
        tr, te = df[df.cell != test], df[df.cell == test]
        y = te.soh.values
        g = gpr().fit(tr[FEATS].values, tr.soh.values)
        mu, sd = gpr_predict(g, te[FEATS].values)
        lin_f = make_pipeline(StandardScaler(), Ridge(1.0)).fit(tr[FEATS].values, tr.soh.values)
        lin_c = LinearRegression().fit(tr[["cycle"]].values, tr.soh.values)
        tg = TrendGPR().fit(tr[FEATS].values, tr.soh.values)
        cand = {
            "GPR, RBF only (v1)": (mu, sd),
            "Ridge trend + GPR on residuals (v2)": tg.predict(te[FEATS].values),
            "Ridge (same features)": (lin_f.predict(te[FEATS].values), None),
            "Linear on cycle number": (lin_c.predict(te[["cycle"]].values), None),
            "Mean of training cells": (np.full(len(te), tr.soh.mean()), None),
        }
        for name, (p, s) in cand.items():
            results.append(dict(scheme="leave-one-cell-out", test_cell=test, model=name, **metrics(y, p, s)))
        m2, s2 = tg.predict(te[FEATS].values)
        preds.append(pd.DataFrame(dict(scheme="leave-one-cell-out", cell=test, cycle=te.cycle.values,
                                       soh=y, gpr_mean=m2, gpr_sd=s2)))

    # ---- 2. forward-in-time, per cell ----
    for cell in CELLS:
        tr, te = forward_split(df[df.cell == cell], 0.6)
        y = te.soh.values
        g = gpr().fit(tr[FEATS].values, tr.soh.values)
        mu, sd = gpr_predict(g, te[FEATS].values)
        lin_c = LinearRegression().fit(tr[["cycle"]].values, tr.soh.values)
        lin_f = make_pipeline(StandardScaler(), Ridge(1.0)).fit(tr[FEATS].values, tr.soh.values)
        tg = TrendGPR().fit(tr[FEATS].values, tr.soh.values)
        cand = {
            "GPR, RBF only (v1)": (mu, sd),
            "Ridge trend + GPR on residuals (v2)": tg.predict(te[FEATS].values),
            "Ridge (same features)": (lin_f.predict(te[FEATS].values), None),
            "Linear on cycle number": (lin_c.predict(te[["cycle"]].values), None),
            "Last training value": (np.full(len(te), tr.soh.iloc[-1]), None),
        }
        for name, (p, s) in cand.items():
            results.append(dict(scheme="forward-in-time (60/40)", test_cell=cell, model=name, **metrics(y, p, s)))
        m2, s2 = tg.predict(te[FEATS].values)
        preds.append(pd.DataFrame(dict(scheme="forward-in-time (60/40)", cell=cell, cycle=te.cycle.values,
                                       soh=y, gpr_mean=m2, gpr_sd=s2)))

    R = pd.DataFrame(results)
    R.to_csv(f"{out}/results.csv", index=False)
    pd.concat(preds).to_csv(f"{out}/predictions.csv", index=False)
    summ = R.groupby(["scheme", "model"])[["rmse", "mae", "cov95"]].mean().round(3)
    print(summ.to_string())
    print("\nper-cell:\n", R.round(3).to_string())
    print("\nrows:", len(df), "| cells:", df.cell.value_counts().to_dict())
    print("SOH range per cell:\n", df.groupby("cell").soh.agg(["min", "max"]).round(1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
