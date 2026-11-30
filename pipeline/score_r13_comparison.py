from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from paths import ROOT, SAVED


HORIZONS = np.array([1, 3, 6, 12, 24])
QUANTILES = np.array([.05, .50, .95])
MODELS = ("Persistence", "Seasonal naive", "LSTM", "CNN-LSTM")
METRICS = ("RMSE", "MAE", "R2", "Pinball", "PICP", "MPIW")


def hourly_load(path):
    minute = pd.read_csv(path, usecols=lambda n: n == "Date" or n.endswith("(kW)"))
    date = pd.to_datetime(minute.pop("Date"), format="mixed")
    assert date.is_monotonic_increasing and date.is_unique
    power = minute.set_index(date).ffill()
    assert power.notna().all().all()
    return power.sum(axis=1).resample("h").mean()


def score(actual, predicted):
    result = {}
    prediction = predicted[:, 1] if predicted.ndim == 2 else predicted
    error = actual - prediction
    result.update(
        RMSE=float(np.sqrt(np.mean(error**2))),
        MAE=float(np.mean(np.abs(error))),
        R2=float(1 - np.sum(error**2) / np.sum((actual-actual.mean())**2)),
    )
    if predicted.ndim == 2:
        quantile_error = actual[:, None] - predicted
        lo, hi = np.sort(predicted[:, (0, 2)], axis=1).T
        result.update(
            Pinball=float(np.maximum(QUANTILES*quantile_error, (QUANTILES-1)*quantile_error).mean()),
            PICP=float(100*np.mean((actual >= lo) & (actual <= hi))),
            MPIW=float(np.mean(hi-lo)),
        )
    return result


def run(repo, previous, out, baselines_only=False, lstm_runs=None):
    cnn = previous / "multi/CNN-LSTM/42"
    lstm = (lstm_runs or out) / "multi/LSTM/42"
    raw = hourly_load(repo / "data/raw/Floor6.csv")
    with np.load(cnn / "predictions.npz") as evidence:
        origin, target, cnn_quantile, horizons = (
            evidence[name] for name in ("origin", "actual", "predicted", "horizons")
        )
    assert len(origin) == 1676 and target.shape == (1676, 5)
    assert np.array_equal(horizons, HORIZONS)
    hour = np.timedelta64(1, "h")
    test = raw.iloc[int(len(raw)*.85):]
    assert len(test) == 1723
    np.testing.assert_array_equal(origin, test.index[24:24+len(origin)].to_numpy())
    verifying = origin[:, None] + (HORIZONS[None, :] - 1)*hour
    archived_targets = raw.reindex(verifying.ravel()).to_numpy().reshape(target.shape)
    np.testing.assert_allclose(target, archived_targets, atol=1e-9, rtol=0)
    persist_source = origin - hour
    seasonal_source = verifying - 24*hour
    assert (seasonal_source < origin[:, None]).all() and (persist_source < origin).all()
    persistence = np.broadcast_to(raw.reindex(persist_source).to_numpy()[:, None], target.shape)
    seasonal = raw.reindex(seasonal_source.ravel()).to_numpy().reshape(target.shape)
    assert np.array_equal(seasonal[:, -1], persistence[:, -1])
    assert np.isfinite(persistence).all() and np.isfinite(seasonal).all()
    np.savez_compressed(out / "deterministic_predictions.npz", origin=origin, target=target, horizons=horizons,
                        seasonal_source=seasonal_source, persistence_source=persist_source,
                        seasonal=seasonal, persistence=persistence)
    forecast = {"Persistence": persistence, "Seasonal naive": seasonal, "CNN-LSTM": cnn_quantile}
    if not baselines_only:
        with np.load(lstm / "predictions.npz") as evidence:
            np.testing.assert_array_equal(evidence["origin"], origin)
            np.testing.assert_array_equal(evidence["horizons"], HORIZONS)
            np.testing.assert_allclose(evidence["actual"], target, atol=1e-10, rtol=0)
            forecast["LSTM"] = evidence["predicted"]
    metrics = []
    for j, lead in enumerate(HORIZONS):
        for name in MODELS:
            if name not in forecast:
                continue
            forecast_array = forecast[name]
            scores = score(target[:, j], forecast_array[:, j])
            if name in ("LSTM", "CNN-LSTM"):
                source = lstm if name == "LSTM" else cnn
                archived = json.loads((source / "metrics.json").read_text())[j]
                assert archived["Horizon (hours)"] == lead and archived["Seed"] == 42
                for field, key in zip(
                    METRICS, ("RMSE (kWh)", "MAE (kWh)", "R-squared",
                              "Mean Pinball Loss (kWh)", "PICP (%)", "MPIW (kWh)"), strict=True,
                ):
                    np.testing.assert_allclose(scores[field], archived[key], rtol=1e-6, atol=1e-8)
            metrics.append({"Horizon": int(lead), "Model": name, **scores})
    data = pd.DataFrame(metrics)
    assert len(data) == (15 if baselines_only else 20)
    data.to_csv(out / ("preliminary_scores.csv" if baselines_only else "matched_scores.csv"), index=False)

    archived = pd.read_csv(repo / "outputs/metrics/probabilistic_one_step_five_seed_per_seed.csv")
    archived = archived.groupby("Model").mean(numeric_only=True)
    revised = pd.read_csv(previous / "one_step_summary.csv").set_index("Model")
    for metric in ("Mean Pinball Loss (kWh)", "MPIW (kWh)"):
        assert archived[metric].idxmax() == "Transformer"
        assert revised[metric + " mean"].idxmax() == "Transformer"
    print(data.round(4).to_string(index=False))
    print(f"Verified all {len(origin)} matched origins from {origin[0]} through {origin[-1]}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--previous", type=Path, default=SAVED / "r12_audit")
    p.add_argument("--lstm-runs", type=Path, default=SAVED / "r13_audit")
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--baselines-only", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run(a.repo, a.previous, a.out, a.baselines_only, a.lstm_runs)
