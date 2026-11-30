from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss


BUDGETS = (1, 3, 7, 14)
MODES = ("scratch", "transfer")
QUANTILES = np.array([.05, .50, .95])
N_TEST = 1953


def score(actual, q):
    q05, q50, q95 = q.T
    lo, hi = np.minimum(q05, q95), np.maximum(q05, q95)
    error = actual[:, None] - q
    loss = float(np.maximum(QUANTILES * error, (QUANTILES - 1) * error).mean())
    independent = np.mean([mean_pinball_loss(actual, values, alpha=tau)
                           for tau, values in zip(QUANTILES, q.T, strict=True)])
    np.testing.assert_allclose(loss, independent, rtol=1e-12, atol=1e-12)
    return {
        "RMSE (kWh)": float(np.sqrt(np.mean((actual - q50)**2))),
        "PICP (%)": 100 * float(np.mean((lo <= actual) & (actual <= hi))),
        "MPIW (kWh)": float(np.mean(hi-lo)),
        "Pinball (kWh)": loss,
        "Any crossing count": int(np.count_nonzero((q05 > q50) | (q50 > q95))),
        "Reversed outer count": int(np.count_nonzero(q05 > q95)),
        "PICP without endpoint ordering (%)": 100 * float(np.mean((q05 <= actual) & (actual <= q95))),
    }


def comparison(previous, protocol_audit):
    prior = pd.read_csv(previous / "floor4_per_window.csv").set_index(["days", "window"], verify_integrity=True)
    assert set(prior.index) == {(day, w) for day in BUDGETS for w in range(1, 11)}
    audit = json.loads(protocol_audit.read_text())
    test = audit["floor4_splits"]["test"]
    origins = pd.date_range(test["first_target"], test["last_hour"], freq="h").to_numpy()
    assert len(origins) == N_TEST == test["targets"]
    actual_reference = None
    all_records = []
    for (day, window), trial in prior.sort_index().iterrows():
        with np.load(previous / "floor4_sensitivity" / f"{day}d_{window:02d}.npz") as saved:
            identifiers = int(saved["day"]), int(saved["window"]), int(saved["start"])
            assert identifiers == (day, window, trial["start"])
            assert identifiers[-1] == audit["floor4_starts"][str(day)][window-1]
            np.testing.assert_array_equal(saved["origin"], origins)
            actual = np.asarray(saved["actual"], dtype=np.float64)
            assert actual.shape == (N_TEST,) and np.isfinite(actual).all()
            if actual_reference is None:
                actual_reference = actual
            else:
                np.testing.assert_allclose(actual, actual_reference, atol=1e-5, rtol=1e-5)
            for mode in MODES:
                q = np.asarray(saved[mode], dtype=np.float64)
                assert q.shape == (N_TEST, 3) and np.isfinite(q).all()
                result = score(actual, q)
                np.testing.assert_allclose(result["RMSE (kWh)"], trial[mode], atol=1e-5, rtol=1e-6)
                all_records.append({"Days": day, "Window": window, "Start": identifiers[-1],
                                    "Mode": mode, "Test forecasts": N_TEST, **result})
    window = pd.DataFrame(all_records)
    assert len(window) == 80
    scores = ("RMSE (kWh)", "PICP (%)", "MPIW (kWh)", "Pinball (kWh)", "PICP without endpoint ordering (%)")
    groups = window.groupby(["Days", "Mode"])
    budget = groups[list(scores)].mean().join(groups[["Any crossing count", "Reversed outer count",
                                                      "Test forecasts"]].sum())
    budget["Windows"] = groups.size()
    assert (budget["Windows"] == 10).all()
    budget["Any crossing (%)"] = 100 * budget["Any crossing count"] / budget["Test forecasts"]
    budget["Reversed outer (%)"] = 100 * budget["Reversed outer count"] / budget["Test forecasts"]
    scratch, transfer = (budget.xs(m, level="Mode") for m in MODES)
    assert all((transfer[name] < scratch[name]).all() for name in scores)
    assert (scratch["PICP (%)"] < 90).all() and (transfer["PICP (%)"] < 90).all()
    rmse_prior = pd.read_csv(previous / "floor4_summary.csv").set_index("days")
    np.testing.assert_allclose(scratch["RMSE (kWh)"], rmse_prior.loc[list(map(str, BUDGETS)), "scratch_mean"])
    np.testing.assert_allclose(transfer["RMSE (kWh)"], rmse_prior.loc[list(map(str, BUDGETS)), "transfer_mean"])
    return window, budget


def main():
    p = argparse.ArgumentParser()
    p.add_argument("previous", type=Path)
    p.add_argument("protocol_audit", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    window, budget = comparison(a.previous, a.protocol_audit)
    a.out.mkdir(parents=True, exist_ok=True)
    window.to_csv(a.out / "floor4_interval_per_window.csv", index=False)
    budget.to_csv(a.out / "floor4_interval_by_budget.csv")
    print(budget.round(4).to_string())


if __name__ == "__main__":
    main()
