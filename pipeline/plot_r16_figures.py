from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd
from paths import SAVED


WORK = SAVED
INK, GRID, BLUE, TEAL, OCHRE = "#252A30", "#DBE2E7", "#234F73", "#23655E", "#854622"
FILL = {BLUE: "#EEF4F8", TEAL: "#EDF5F2", OCHRE: "#FAF3EE", INK: "#F4F6F8"}
FONT = "Times New Roman"
WIDTH = 6.25
LABELS = {
    "Total_kWh": "Recent total load",
    "Hour_cos": "Hour of day (cosine)",
    "Hour_sin": "Hour of day (sine)",
    "IsWeekend": "Weekend status",
    "Indoor_Lux_Avg": "Indoor illuminance",
    "Indoor_Temp_mask": "Temperature availability",
    "IsHoliday": "Holiday status",
    "WeekOfYear_sin": "Week of year (sine)",
    "Indoor_Lux_mask": "Illuminance availability",
    "Month_sin": "Month (sine)",
}


def finish(fig, out, number):
    fig.savefig(out / f"figure{number}.png", dpi=450, facecolor="white")
    plt.close(fig)


def diagram(height):
    fig = plt.figure(figsize=(WIDTH, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, height))
    ax.set_axis_off()
    return fig, ax, []


def box(ax, entries, rect, heading, detail, accent=BLUE, *, strap=None):
    x, y, w, h = rect
    ax.add_patch(Rectangle((x, y), w, h, facecolor=FILL[accent], edgecolor=accent, linewidth=.9))
    title = ax.text(x+w/2, y+h-.10, heading, ha="center", va="top",
                    fontsize=11.1, fontweight="bold", color=accent)
    offset = .34
    if strap:
        role = ax.text(x+w/2, y+h-offset, strap, ha="center", va="top",
                       fontsize=9.5, color=INK, fontstyle="italic")
        entries.append((rect, role))
        offset += .25
    body = ax.text(x+w/2, y+h-offset, detail, ha="center", va="top",
                   fontsize=10.25, linespacing=1.24, color=INK)
    entries.extend(((rect, title), (rect, body)))


def arrow(ax, a, b, color=INK):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10,
                                shrinkA=0, shrinkB=0, lw=.9, color=color))


def line(ax, *points):
    ax.plot(*zip(*points), color=INK, lw=.9, solid_capstyle="butt")


def fit(fig, ax, entries):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for (x, y, w, h), text in entries:
        x0, y0 = ax.transData.transform((x+.045, y+.035))
        x1, y1 = ax.transData.transform((x+w-.045, y+h-.035))
        a = text.get_window_extent(renderer)
        assert x0 <= a.x0 and a.x1 <= x1 and y0 <= a.y0 and a.y1 <= y1, (
            text.get_text(), a.bounds, (x0, y0, x1, y1)
        )


def workflow(out):
    fig, ax, t = diagram(3.76)
    box(ax, t, (.07, 2.84, 2.95, .84), "Floor 6 input data",
        "Completed-hour load and indoor sensors\nCalendar inputs; weather disabled")
    box(ax, t, (3.23, 2.84, 2.95, .84), "Chronological split",
        "8,040 training; 1,723 validation;\n1,723 test hours before lookbacks")
    arrow(ax, (3.02, 3.27), (3.23, 3.27))
    box(ax, t, (.54, 1.76, 5.17, .84), "Train-only preprocessing and one-step benchmark",
        "Training-load treatment and scaling; 24 h within-split lookbacks.\nLSTM, CNN-LSTM and Transformer compared across five runs each.", INK)
    arrow(ax, (4.70, 2.84), (4.70, 2.60))
    line(ax, (3.125, 1.76), (3.125, 1.53))
    line(ax, (1.06, 1.53), (5.19, 1.53))
    for x in (1.06, 3.125, 5.19):
        arrow(ax, (x, 1.53), (x, 1.31))
    box(ax, t, (.07, .08, 1.98, 1.23), "Multi-horizon comparison",
        "Direct LSTM and CNN-LSTM\n1, 3, 6, 12 and 24 h\nTwo naive baselines", BLUE)
    box(ax, t, (2.135, .08, 1.98, 1.23), "Floor 6 screening",
        "One-step CNN-LSTM\nInterval flags and one\nupper-bound explanation", TEAL)
    box(ax, t, (4.20, .08, 1.98, 1.23), "Floor 4 adaptation",
        "Floor 6 CNN-LSTM weights\nSeparate labeled validation\nCompare error, intervals, flags", OCHRE)
    fit(fig, ax, t)
    finish(fig, out, 1)


def transfer(out):
    fig, ax, t = diagram(3.76)
    box(ax, t, (.07, 2.43, 1.66, 1.24), "Floor 6 source",
        "Seed-42 CNN-LSTM\nWeather disabled\nAligned feature order", BLUE)
    box(ax, t, (1.94, 2.43, 4.24, 1.24), "Floor 4 data shared by both branches",
        "Ten paired windows per budget (1, 3, 7 or 14 days)\n24 to 336 adaptation targets + 24 h context per window\n1,952 separate labeled validation targets + 24 h context\nValidation for recipe selection and early stopping", TEAL)
    line(ax, (4.06, 2.43), (4.06, 2.21))
    line(ax, (2.43, 2.21), (4.71, 2.21))
    arrow(ax, (.90, 2.43), (.90, 1.99), BLUE)
    for x in (2.43, 4.71):
        arrow(ax, (x, 2.21), (x, 1.99))
    box(ax, t, (.07, 1.13, 2.96, .86), "Transfer learning",
        "Freeze convolution; fine-tune both\nLSTMs and the quantile output head.", BLUE)
    box(ax, t, (3.22, 1.13, 2.96, .86), "Train from scratch",
        "Initialize with random weights; train all\nlayers using the same adaptation window.", TEAL)
    line(ax, (1.55, 1.13), (1.55, .96), (4.70, .96), (4.70, 1.13))
    arrow(ax, (3.125, .96), (3.125, .80))
    box(ax, t, (.35, .08, 5.55, .72), "Common held-out Floor 4 test block",
        "1,953 targets: paired RMSE, pinball loss, coverage, interval width and flags.", INK)
    fit(fig, ax, t)
    finish(fig, out, 3)


def uses(out):
    fig, ax, t = diagram(2.02)
    panels = (
        ("Day-to-day forecasts", "Facility operators and planners",
         "Compare uncertainty\nacross lead times.\nPotential uses: scheduling\nand demand planning.", BLUE),
        ("Candidate screening", "Facility teams",
         "Review interval flags.\nFloor 6 case: SHAP explains\na model bound, not a fault.", TEAL),
        ("Cross-floor adaptation", "Energy analysts",
         "1 to 14 adaptation days\nplus 1,952 labeled\nvalidation hours.\nLower median error, but\nmore hours flagged.", OCHRE),
    )
    for x, (title, strap, detail, ink) in zip((.07, 2.135, 4.20), panels, strict=True):
        box(ax, t, (x, .08, 1.98, 1.86), title, detail, ink, strap=strap)
    fit(fig, ax, t)
    finish(fig, out, 10)


def axes_style(ax):
    ax.grid(axis="x", color=GRID, linewidth=.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A6B0B8")
    ax.tick_params(axis="both", color="#A6B0B8", labelsize=9.8)


def horizons(out):
    a = pd.read_csv(WORK / "r13_audit/matched_scores.csv")
    a = a[a.Model == "CNN-LSTM"].sort_values("Horizon")
    assert a.Horizon.tolist() == [1, 3, 6, 12, 24]
    fig = plt.figure(figsize=(5.40, 2.56), facecolor="white")
    ax = fig.add_axes([.126, .21, .748, .64])
    right = ax.twinx()
    axes_style(ax)
    ax.grid(axis="y", color=GRID, linewidth=.55)
    right.spines[["top", "left", "bottom"]].set_visible(False)
    right.spines["right"].set_color("#A6B0B8")
    left_plots = [
        ax.plot(a.Horizon, a[key], style, color=color, lw=1.5, ms=4.1, label=key)[0]
        for key, style, color in (("RMSE", "o-", BLUE), ("MAE", "s-", "#BA561A"))
    ]
    width = right.plot(a.Horizon, a.MPIW, "^-", color="#AB4F83", lw=1.5, ms=4.3, label="MPIW")[0]
    ax.set(xlabel="Forecast horizon (hours)", ylabel="RMSE and MAE (kWh)",
           xticks=a.Horizon, ylim=(2.4, 7.7))
    right.set(ylabel="MPIW (kWh)", ylim=(15.5, 24.8), yticks=np.arange(16, 25, 2))
    ax.set_yticks(np.arange(3, 8))
    right.tick_params(labelsize=9.8, color="#A6B0B8")
    fig.legend(handles=[*left_plots, width], ncol=3, loc="upper center", bbox_to_anchor=(.5, 1),
               frameon=False, fontsize=10.4)
    finish(fig, out, 6)


def swarm_positions(values, edges):
    ids = np.digitize(values, edges)
    y = np.zeros(len(ids))
    for i in np.unique(ids):
        mask = np.flatnonzero(ids == i)
        half = min(.32, .045 * (len(mask)-1))
        y[mask] = np.linspace(-half, half, len(mask))
    return y


def explanations(out):
    with np.load(WORK / "r16_audit/global_median_shap.npz") as a:
        index = np.array(a["order"][:10])[::-1]
        global_names = a["feature_name"][index]
        x = a["contribution"][:, index]
    stats = json.loads((WORK / "r23_audit/verified_case.json").read_text())
    local = stats["attribution_kwh"]
    local_features = sorted(local, key=lambda k: abs(local[k]))[-6:]
    assert set(global_names) | set(local_features) <= LABELS.keys()
    fig = plt.figure(figsize=(WIDTH, 4.58), facecolor="white")
    top = fig.add_axes([.268, .573, .65, .356])
    axes_style(top)
    top.axvline(0, color="#6E7A82", lw=.65)
    limits = (min(float(x.min()), -20), max(float(x.max()), 60))
    edges = np.linspace(*limits, 35)
    # Attributions span 24 lags; a single color value would obscure that distinction.
    for i, effect in enumerate(x.T):
        top.scatter(effect, i+swarm_positions(effect, edges), color=BLUE,
                    alpha=.80, s=6.0, linewidths=0)
    top.set(yticks=np.arange(len(global_names)), yticklabels=[LABELS[k] for k in global_names],
            xlabel="Contribution to median forecast (kWh)", ylim=(-.58, 9.58))
    top.tick_params(axis="y", length=0, pad=4)
    top.set_title("(a) Global median forecast", fontsize=11.3, pad=5)

    bottom = fig.add_axes([.268, .108, .65, .305])
    axes_style(bottom)
    values = [local[k] for k in local_features]
    bottom.barh([LABELS[k] for k in local_features], values, height=.70,
                color=[BLUE if v < 0 else "#A82A3D" for v in values])
    bottom.axvline(0, color="#6E7A82", lw=.75)
    bottom.tick_params(axis="y", length=0, pad=4)
    bottom.set(xlabel="Contribution to upper bound (kWh)", xlim=(-11.0, 2.25),
               xticks=np.arange(-10, 3, 2))
    bottom.set_title("(b) Local upper bound, first flag", fontsize=11.3, pad=5)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in (top, bottom):
        bounds = ax.get_tightbbox(renderer)
        assert fig.bbox.contains(bounds.x0, bounds.y0) and fig.bbox.contains(bounds.x1, bounds.y1)
    assert bottom.get_tightbbox(renderer).y1 < top.get_tightbbox(renderer).y0
    finish(fig, out, 8)


def outlier_diagnostic(out):
    from sklearn.ensemble import IsolationForest

    load = pd.read_csv(WORK / "r12_audit/floor6_alignment.csv").causal_load
    observed = load.iloc[:8040]
    flagged = IsolationForest(contamination=.01, random_state=42).fit_predict(
        observed.to_numpy().reshape(-1, 1)
    ) == -1
    replacement = observed.quantile(.995)
    assert flagged.sum() == 80 and (observed[flagged] < replacement).sum() == 39
    adjusted = load.copy()
    adjusted.iloc[np.flatnonzero(flagged)] = replacement
    fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.65), layout="constrained")
    for ax, values, heading in zip(
        axes, (load, adjusted), ("Before replacement", "After training-only replacement"), strict=True
    ):
        axes_style(ax)
        ax.grid(axis="y", color=GRID, linewidth=.55)
        ax.boxplot(
            values, widths=.7, patch_artist=True, boxprops={"facecolor": BLUE},
            medianprops={"color": "white"}, flierprops={"markersize": 2.1},
        )
        ax.set(xticks=[], ylim=(-6, 132), ylabel="Hourly total (kWh)", title=heading)
    finish(fig, out, "S11")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({
        "font.family": FONT, "font.size": 10.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    }):
        for action in (workflow, transfer, uses, horizons, explanations, outlier_diagnostic):
            action(args.out)
    print("Rebuilt Figures 1, 3, 6, 8, 10 and S11.")
