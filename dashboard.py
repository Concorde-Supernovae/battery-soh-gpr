"""Builds a self-contained HTML dashboard from the pipeline outputs.
Run: python3 -I dashboard.py <out-folder>
"""
import sys
import numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

out = sys.argv[1]
tab = pd.read_csv(f"{out}/soh_table.csv")
pred = pd.read_csv(f"{out}/predictions.csv")
res = pd.read_csv(f"{out}/results.csv")
CELLS = ["B0005", "B0006", "B0007", "B0018"]
COL = {"B0005": "#1f77b4", "B0006": "#d95f02", "B0007": "#2a9d4a", "B0018": "#7b3fa0"}

fwd = pred[pred.scheme.str.startswith("forward")]
loo = pred[pred.scheme.str.startswith("leave")]

fig = make_subplots(
    rows=2, cols=2, vertical_spacing=0.16, horizontal_spacing=0.09,
    specs=[[{"type": "xy"}, {"type": "xy"}], [{"type": "xy"}, {"type": "table"}]],
    subplot_titles=("Forward in time: train on first 60% of cycles, predict the rest (95% band)",
                    "Leave one cell out: predicted vs actual SOH",
                    "Where the model is wrong: forward-in-time error by cycle",
                    "Mean error across the four cells (SOH percentage points)"))

# 1. forward-in-time curves
for c in CELLS:
    t = tab[tab.cell == c]; f = fwd[fwd.cell == c]
    n_tr = len(t) - len(f)
    fig.add_trace(go.Scatter(x=t.cycle, y=t.soh, mode="lines", line=dict(color=COL[c], width=1.6),
                             name=f"{c} actual", legendgroup=c), 1, 1)
    up, lo = f.gpr_mean + 1.96 * f.gpr_sd, f.gpr_mean - 1.96 * f.gpr_sd
    fig.add_trace(go.Scatter(x=list(f.cycle) + list(f.cycle[::-1]), y=list(up) + list(lo[::-1]),
                             fill="toself", fillcolor=COL[c], opacity=0.18, line=dict(width=0),
                             hoverinfo="skip", showlegend=False, legendgroup=c), 1, 1)
    fig.add_trace(go.Scatter(x=f.cycle, y=f.gpr_mean, mode="lines",
                             line=dict(color=COL[c], width=1.6, dash="dash"),
                             name=f"{c} predicted", legendgroup=c, showlegend=False), 1, 1)
fig.update_xaxes(title_text="Discharge cycle", row=1, col=1)
fig.update_yaxes(title_text="State of health (%)", row=1, col=1)

# 2. leave-one-cell-out scatter
for c in CELLS:
    l = loo[loo.cell == c]
    fig.add_trace(go.Scatter(x=l.soh, y=l.gpr_mean, mode="markers", marker=dict(color=COL[c], size=5, opacity=.7),
                             name=c, legendgroup=c, showlegend=False,
                             hovertemplate=f"{c}<br>actual %{{x:.1f}}<br>pred %{{y:.1f}}<extra></extra>"), 1, 2)
fig.add_trace(go.Scatter(x=[55, 101], y=[55, 101], mode="lines", line=dict(color="#888", dash="dot"),
                         showlegend=False, hoverinfo="skip"), 1, 2)
fig.update_xaxes(title_text="Actual SOH (%)", row=1, col=2)
fig.update_yaxes(title_text="Predicted SOH (%)", row=1, col=2)

# 3. error by cycle
for c in CELLS:
    f = fwd[fwd.cell == c]
    fig.add_trace(go.Scatter(x=f.cycle, y=f.gpr_mean - f.soh, mode="lines", line=dict(color=COL[c], width=1.3),
                             name=c, legendgroup=c, showlegend=False), 2, 1)
fig.add_hline(y=0, line=dict(color="#888", dash="dot"), row=2, col=1)
fig.update_xaxes(title_text="Discharge cycle", row=2, col=1)
fig.update_yaxes(title_text="Prediction error (pp)", row=2, col=1)

# 4. results table
g = res.groupby(["scheme", "model"])[["rmse", "mae", "cov95"]].mean().reset_index()
g["scheme"] = g.scheme.replace({"forward-in-time (60/40)": "Forward in time", "leave-one-cell-out": "Leave one cell out"})
g = g.sort_values(["scheme", "rmse"])
fig.add_trace(go.Table(
    header=dict(values=["Validation", "Model", "RMSE", "MAE", "95% cover"], fill_color="#e8e8e8",
                align="left", font=dict(size=12)),
    cells=dict(values=[g.scheme, g.model, g.rmse.round(2), g.mae.round(2),
                       g.cov95.map(lambda v: "" if pd.isna(v) else f"{v*100:.0f}%")],
               align="left", font=dict(size=11), height=24),
    columnwidth=[1.1, 2.4, .6, .6, .8]), 2, 2)

fig.update_layout(
    title=dict(text="Battery state-of-health estimation with Gaussian Process Regression "
                    "<br><sup>NASA Li-ion aging data, cells B0005, B0006, B0007, B0018 (636 discharge cycles)</sup>",
               x=0.01),
    height=860, template="plotly_white", font=dict(family="Helvetica, Arial, sans-serif", size=12),
    legend=dict(orientation="h", y=-0.08), margin=dict(l=60, r=30, t=100, b=60))
for a in fig.layout.annotations:
    a.font.size = 12
fig.write_html(f"{out}/soh_dashboard.html", include_plotlyjs=True, full_html=True)
print("ok")
