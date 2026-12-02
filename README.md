# Battery State-of-Health Estimation with Gaussian Process Regression

NASA Li-ion battery aging data (cells B0005, B0006, B0007, B0018), 636 discharge cycles.
Built in October 2026, published December 2026.

## What it does
1. Reads each cell's discharge cycles and computes **SOH = capacity / first-cycle capacity**.
2. Builds health indicators from a *partial* window of each discharge curve:
   time to reach 3.8 V and 3.5 V, mean and max temperature, voltage at t = 600 s.
   **Total discharge time is deliberately excluded.** At constant current it is almost the same
   quantity as capacity, so using it would leak the target.
3. Fits models and compares them with simple baselines under two leakage-aware validations:
   - **Forward in time:** train on the first 60% of each cell's cycles, predict the last 40%.
   - **Leave one cell out:** train on three cells, predict the fourth.
4. Writes an interactive Plotly dashboard (`soh_dashboard.html`).

## Models
| Model | Idea |
|---|---|
| Mean / last value / linear on cycle number | Baselines |
| Ridge on the health indicators | Strong simple baseline |
| **GPR, RBF only (v1)** | First attempt |
| **Ridge trend + GPR on residuals (v2)** | Fix for v1; gives calibrated uncertainty |

## Results (mean over the four cells, SOH percentage points)
| Validation | Model | RMSE | MAE | 95% interval coverage |
|---|---|---|---|---|
| Forward in time | Ridge trend + GPR (v2) | **1.01** | 0.77 | 96% |
| Forward in time | Ridge, same features | 1.02 | 0.82 | n/a |
| Forward in time | Linear on cycle number | 3.48 | 3.02 | n/a |
| Forward in time | GPR, RBF only (v1) | 5.05 | 3.91 | 100% (very wide) |
| Leave one cell out | Ridge, same features | **2.11** | 1.87 | n/a |
| Leave one cell out | Ridge trend + GPR (v2) | 2.47 | 2.11 | 65% |
| Leave one cell out | GPR, RBF only (v1) | 4.28 | 3.53 | 56% |
| Leave one cell out | Linear on cycle number | 5.89 | 5.32 | n/a |

## What I learned / honest limitations
- A plain RBF GPR **fails to extrapolate**: once test SOH leaves the training range it reverts toward the mean
  (v1 forward-in-time RMSE 5.05, worse than a linear baseline). The v2 design (linear trend + GP on residuals)
  was chosen *after* seeing v1 fail, so it is a design fix, not an untouched pre-registered choice.
- In-cell, v2 matches the best baseline on accuracy (1.01 vs 1.02) and its 95% intervals are well calibrated (96%).
  Its main benefit over ridge is the uncertainty estimate, not accuracy.
- Across cells, ridge is slightly more accurate than v2, and v2 is **overconfident** (65% coverage vs 95% nominal).
  Cells age differently, and four cells is a small sample.
- Error grows late in life on B0006, the fastest-degrading cell (up to about 5 points at its last cycles).
- Only four cells, one temperature, one discharge protocol. These results do not claim to generalize to other chemistries or field data.

## Tests
`test_soh_pipeline.py` has nine automated checks (pytest). They confirm that total discharge time is not used as a feature,
that the forward-in-time split never trains on later cycles, that feature extraction behaves on edge cases,
that the GP model returns positive uncertainty, and (with `SOH_DATA` set) that SOH starts at 100% and cycles are sequential for each cell.
Run: `SOH_DATA=<folder with .mat files> python3 -m pytest -q test_soh_pipeline.py`

## Files
- `soh_pipeline.py`: data loading, features, models, validation
- `test_soh_pipeline.py`: automated tests
- `dashboard.py`: builds the dashboard
- `soh_table.csv`, `results.csv`, `predictions.csv`: outputs
- `soh_dashboard.html`: interactive Plotly dashboard (open in a browser)
- Data: NASA Prognostics Center of Excellence (PCoE) Li-ion Battery Aging dataset (public). The `.mat` files are not included in this repo, download them from the NASA PCoE data repository.

Install: `pip install -r requirements.txt`
Run: `python3 soh_pipeline.py <folder-with-mat-files> <output-folder>` then `python3 dashboard.py <output-folder>`.
