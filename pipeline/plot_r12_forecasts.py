from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
BLUE, ORANGE, PINK, BAND, RED = "#1F4E79", "#D55E00", "#CC79A7", "#56B4E9", "#B2182B"


def finish(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_forecasts(output, origin, actual, pred):
    q05, median, q95 = pred.T
    lower, upper = np.minimum(q05, q95), np.maximum(q05, q95)
    figs = output / "figures"
    figs.mkdir(exist_ok=True)
    fig, axis = plt.subplots(figsize=(9.2, 4.5), layout="constrained")
    hours = np.arange(len(actual))
    axis.fill_between(hours, lower, upper, color=BAND, alpha=.25, label=r"$q_{05}$–$q_{95}$ interval")
    axis.plot(hours, actual, color=BLUE, lw=1.0, label="Actual load")
    axis.plot(hours, median, "--", color=ORANGE, lw=1.0, label="Median prediction")
    axis.set(title="CNN-LSTM one-step test forecasts", xlabel="Time step (hour)", ylabel="Total load (kWh)")
    axis.title.set_fontsize(19)
    axis.xaxis.label.set_size(17)
    axis.yaxis.label.set_size(17)
    axis.tick_params(labelsize=16)
    axis.legend(ncols=3, loc="upper center", fontsize=16)
    finish(fig, figs / "figure5.png")

    flags = (actual < lower) | (actual > upper)
    excess = np.maximum(lower - actual, actual - upper)[flags]
    timestamps = pd.DatetimeIndex(origin)
    week_start = pd.Timestamp("2019-08-13")
    week = (timestamps >= week_start) & (timestamps < week_start + pd.Timedelta(days=7))
    first = int(np.flatnonzero(flags)[0])
    if not week[first]:
        week_start = timestamps[first].normalize()
        week = (timestamps >= week_start) & (timestamps < week_start + pd.Timedelta(days=7))
    flagged_times = timestamps[flags]
    hour = np.bincount(flagged_times.hour, minlength=24)
    weekday = np.bincount(flagged_times.dayofweek, minlength=7)
    assert hour.sum() == weekday.sum() == flags.sum()
    with plt.rc_context({
        "font.size": 18, "axes.titlesize": 20, "axes.labelsize": 19,
        "xtick.labelsize": 17, "ytick.labelsize": 17, "legend.fontsize": 17,
    }):
        fig = plt.figure(figsize=(11.1, 8.0), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=(1.8, 1))
        top, left, right = (fig.add_subplot(g) for g in (grid[0, :], grid[1, 0], grid[1, 1]))
        a = week & flags
        top.fill_between(timestamps[week], lower[week], upper[week], color=BAND, alpha=.22, label=r"$q_{05}$–$q_{95}$ interval")
        top.plot(timestamps[week], actual[week], color=BLUE, lw=2.2, label="Actual load")
        top.plot(timestamps[week], median[week], "--", color=ORANGE, lw=2, label="Median forecast")
        top.scatter(timestamps[a], actual[a], s=46, color=RED, label="Candidate", zorder=4)
        top.annotate("First flagged\ncandidate", xy=(timestamps[first], actual[first]),
                     xytext=(.30, .74), textcoords="axes fraction", ha="center",
                     arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#555"},
                     bbox={"facecolor": "white", "edgecolor": "none", "alpha": .92})
        top.set(title=f"(a) One-week subset, {a.sum()} of {flags.sum()} candidates", xlabel="Date", ylabel="Total load (kWh)")
        top.xaxis.set_major_locator(mdates.DayLocator())
        top.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        top.legend(loc="upper left", ncols=4)
        left.bar(range(24), hour, color="#B45F1E")
        left.set(title=f"(b) Full test by hour (N = {flags.sum()})", xlabel="Hour of day", ylabel="Candidate count")
        left.set_xticks(range(0, 24, 3), [f"{h:02}" for h in range(0, 24, 3)])
        right.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], weekday, color="#2E75A3")
        right.set(title=f"(c) Full test by weekday (N = {flags.sum()})", xlabel="Weekday", ylabel="Candidate count")
        for axis in (left, right):
            axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        finish(fig, figs / "figure7.png")
    summary = {
        "count": int(flags.sum()), "rate": float(flags.mean() * 100),
        "mean_excess": float(excess.mean()), "max_excess": float(excess.max()),
        "week_start": str(week_start), "week_end": str(week_start + pd.Timedelta(days=7)),
        "week_count": int(a.sum()), "first_flag_index": first, "first_flag": str(timestamps[first]),
        "first_actual": float(actual[first]), "first_lower": float(lower[first]),
        "first_upper": float(upper[first]), "first_median": float(median[first]),
    }
    (output / "screening.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def plot_horizons(output, data):
    horizons = data["Horizon (hours)"]
    fig, left = plt.subplots(figsize=(7.3, 4.1), layout="constrained")
    right = left.twinx()
    lines = left.plot(horizons, data["RMSE (kWh)"], "o-", lw=2.5, color=BLUE, label="RMSE")
    lines += left.plot(horizons, data["MAE (kWh)"], "s-", lw=2.5, color=ORANGE, label="MAE")
    lines += right.plot(horizons, data["MPIW (kWh)"], "^-", lw=2.5, color=PINK, label="MPIW")
    left.set(title="Forecast error and interval width", xlabel="Forecast horizon (hours)", ylabel="RMSE and MAE (kWh)", xticks=horizons)
    right.set_ylabel("MPIW (kWh)")
    left.title.set_fontsize(19)
    left.xaxis.label.set_size(17)
    for axis in (left, right):
        axis.yaxis.label.set_size(17)
        axis.tick_params(labelsize=16)
    left.legend(lines, [line.get_label() for line in lines], ncols=3, loc="upper left", fontsize=15)
    right.grid(False)
    finish(fig, output / "figures" / "figure6.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    predictions = np.load(args.output / "one_step" / "CNN-LSTM" / "42" / "predictions.npz")
    print(plot_forecasts(args.output, predictions["origin"], predictions["actual"], predictions["predicted"]))
    metrics = pd.read_json(args.output / "multi" / "CNN-LSTM" / "42" / "metrics.json")
    plot_horizons(args.output, metrics)


if __name__ == "__main__":
    main()
