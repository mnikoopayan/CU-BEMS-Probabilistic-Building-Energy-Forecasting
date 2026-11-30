from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from audit_r12_input_availability import ROOT
from plot_r12_forecasts import finish


METRICS = [
    "Mean Pinball Loss (kWh)", "RMSE (kWh)", "MAE (kWh)", "R-squared",
    "CV(RMSE) (%)", "PICP (%)", "MPIW (kWh)",
]


def summarize_one_step(out):
    original_path = ROOT / "outputs" / "metrics" / "probabilistic_one_step_five_seed_per_seed.csv"
    prior = pd.read_csv(original_path)
    revised = pd.DataFrame([
        row
        for file in sorted((out / "one_step").glob("*/*/metrics.json"))
        for row in json.loads(file.read_text())
    ])
    observed = revised.set_index(["Model", "Seed"])
    expected = prior.set_index(["Model", "Seed"])
    if observed.index.duplicated().any() or set(observed.index) != set(expected.index):
        raise ValueError(f"Expected all 15 matched runs, found {len(observed)}")
    reference = None
    for model, seed in observed.index:
        with np.load(out / "one_step" / model / str(seed) / "predictions.npz") as archive:
            actual = archive["actual"].ravel()
            origins = archive["origin"]
            predicted = archive["predicted"]
        assert len(origins) == 1699 and predicted.shape == (1699, 3)
        if reference is None:
            reference = (origins, actual)
        else:
            assert np.array_equal(reference[0], origins)
            np.testing.assert_allclose(reference[1], actual, rtol=0, atol=1e-10)
        error = actual[:, None] - predicted
        taus = np.array([.05, .50, .95])
        score = np.maximum(taus * error, (taus - 1) * error).mean()
        assert np.isclose(score, observed.loc[(model, seed), METRICS[0]], atol=1e-6)
    with np.load(out / "multi" / "CNN-LSTM" / "42" / "predictions.npz") as archive:
        target_indices = np.arange(1676)[:, None] + archive["horizons"] - 1
        assert np.array_equal(archive["origin"], reference[0][:1676])
        assert np.array_equal(archive["actual"], reference[1][target_indices])
    stats = revised.groupby("Model")[METRICS].agg(["mean", "std"])
    stats.columns = [f"{metric} {stat}" for metric, stat in stats.columns]
    stats.to_csv(out / "one_step_summary.csv")
    delta = observed[METRICS] - expected[METRICS]
    delta.to_csv(out / "one_step_paired_changes.csv")
    for model in ["LSTM", "CNN-LSTM", "Transformer"]:
        history = pd.read_csv(out / "one_step" / model / "42" / "history.csv")
        fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
        epochs = history.index + 1
        ax.plot(epochs, history["loss"], label="Training")
        ax.plot(epochs, history["val_loss"], "--", label="Validation")
        ax.set(xlabel="Epoch", ylabel="Mean pinball loss (scaled load)")
        ax.legend()
        finish(fig, out / "figures" / f"history_{model}.png")
    return stats


def summarize_transfer(out):
    runs = []
    reference = None
    for file in sorted((out / "floor4_sensitivity").glob("*.npz")):
        with np.load(file) as record:
            day, window, start = (int(record[key]) for key in ("day", "window", "start"))
            actual = record["actual"]
            origins = record["origin"]
            assert len(actual) == 1953
            if reference is None:
                reference = (origins, actual)
            else:
                assert np.array_equal(reference[0], origins)
                np.testing.assert_allclose(reference[1], actual, rtol=1e-5, atol=1e-5)
            scratch, transfer = [
                float(np.sqrt(np.mean((actual - record[mode][:, 1]) ** 2)))
                for mode in ("scratch", "transfer")
            ]
            runs.append({
                "days": day, "window": window, "start": start, "scratch": scratch,
                "transfer": transfer, "paired": scratch - transfer,
            })
    per_window = pd.DataFrame(runs)
    if len(per_window) != 40 or per_window.duplicated(["days", "window"]).any():
        raise ValueError(f"Expected 40 unique transfer pairs, found {len(per_window)}")
    archived = pd.read_csv(ROOT / "outputs" / "metrics" / "strict_best_recipe_per_window_test.csv")
    archived = archived.rename(columns={"Training Days": "days", "Window Index": "window", "Window Start": "start"})
    columns = ["days", "window", "start"]
    assert per_window[columns].sort_values(columns).reset_index(drop=True).equals(
        archived[columns].sort_values(columns).reset_index(drop=True)
    )
    summary = []
    for day, group in [*per_window.groupby("days"), ("ALL", per_window)]:
        row = {"days": day, "n": len(group)}
        for col in ("scratch", "transfer", "paired"):
            row[f"{col}_mean"] = group[col].mean()
            row[f"{col}_sd"] = group[col].std(ddof=1)
            row[f"{col}_ci"] = t.ppf(.975, len(group) - 1) * row[f"{col}_sd"] / np.sqrt(len(group))
        summary.append(row)
    stats = pd.DataFrame(summary)
    per_window.to_csv(out / "floor4_per_window.csv", index=False)
    stats.to_csv(out / "floor4_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.7, 4.1), layout="constrained")
    budget = stats.iloc[:-1]
    days = budget.days.to_numpy(dtype=int)
    for mode, color, style, label in [
        ("scratch", "#B2182B", "o--", "Train from scratch"),
        ("transfer", "#008837", "o-", "Transfer learning"),
    ]:
        mean, ci = (budget[f"{mode}_{key}"].to_numpy(dtype=float) for key in ("mean", "ci"))
        ax.plot(days, mean, style, color=color, lw=2, label=label)
        ax.fill_between(days, mean - ci, mean + ci, color=color, alpha=.14)
    ax.set(ylabel="Test RMSE (kWh)",
           xlabel="Adaptation training days", xticks=days)
    ax.xaxis.label.set_size(18)
    ax.yaxis.label.set_size(18)
    ax.tick_params(labelsize=17)
    ax.legend(fontsize=16)
    finish(fig, out / "figures" / "figure9.png")
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(summarize_one_step(args.out).round(4))
    print(summarize_transfer(args.out).round(4))


if __name__ == "__main__":
    main()
