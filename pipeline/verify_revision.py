"""Recompute the revision's reported scores from saved predictions, without TensorFlow."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import t

from audit_r12_input_availability import audit_floor
from paths import ROOT, SAVED
from score_r13_comparison import run, score
from score_r15_floor4_intervals import comparison


def assert_close(real, expected):
    pd.testing.assert_frame_equal(real, expected, check_dtype=False, atol=1e-7, rtol=1e-7)


def source_benchmark():
    base = SAVED / "r12_audit"
    recordings = []
    reference = None
    for f in sorted((base / "one_step").glob("*/*/predictions.npz")):
        model, seed = f.parent.parent.name, int(f.parent.name)
        with np.load(f) as data:
            y, q, times = (data[k] for k in ("actual", "predicted", "origin"))
        assert y.shape == (1699,) and q.shape == (1699, 3)
        if reference is None:
            reference = (times, y)
        np.testing.assert_array_equal(times, reference[0])
        np.testing.assert_allclose(y, reference[1], atol=1e-9, rtol=0)
        s = score(y, q)
        row = {"Model": model, "Seed": seed, "Mean Pinball Loss (kWh)": s["Pinball"],
               "RMSE (kWh)": s["RMSE"], "MAE (kWh)": s["MAE"], "R-squared": s["R2"],
               "CV(RMSE) (%)": 100 * s["RMSE"] / y.mean(), "PICP (%)": s["PICP"], "MPIW (kWh)": s["MPIW"]}
        records = json.loads(f.with_name("metrics.json").read_text())
        assert len(records) == 1 and [records[0][k] for k in ("Model", "Seed")] == [model, seed]
        for k, v in row.items():
            if k not in ("Model", "Seed"):
                np.testing.assert_allclose(records[0][k], v, rtol=1e-6, atol=1e-8)
        recordings.append(row)
    runs = pd.DataFrame(recordings)
    assert len(runs) == 15 and runs.groupby("Model").Seed.apply(set).eq(set(range(42, 47))).all()
    summary = runs.drop(columns="Seed").groupby("Model").agg(["mean", "std"])
    summary.columns = [f"{metric} {stat}" for metric, stat in summary.columns]
    assert_close(summary, pd.read_csv(base / "one_step_summary.csv", index_col="Model"))
    print("Floor 6: 15 one-step runs and aggregate scores verified.")


def screening():
    f = SAVED / "r12_audit/one_step/CNN-LSTM/42/predictions.npz"
    with np.load(f) as data:
        y, q, times = (data[k] for k in ("actual", "predicted", "origin"))
    lower, upper = np.sort(q[:, (0, 2)], axis=1).T
    hi, lo = y > upper, y < lower
    ix = np.flatnonzero(hi | lo)
    starts = np.r_[True, np.diff(times[ix]) != np.timedelta64(1, "h")]
    size = np.maximum(y[ix] - upper[ix], lower[ix] - y[ix])
    assert (len(ix), hi.sum(), lo.sum(), starts.sum()) == (154, 84, 70, 110)
    assert ((size <= 1).sum(), ((1 < size) & (size <= 5)).sum(), (size > 5).sum()) == (91, 45, 18)
    case = json.loads((SAVED / "r23_audit/verified_case.json").read_text())
    i = ix[0]
    assert i == case["case_index"] and pd.Timestamp(times[i]) == pd.Timestamp(case["case_bangkok"])
    np.testing.assert_allclose([y[i], upper[i], y[i] - upper[i]],
                               [case[k] for k in ("observed_kwh", "bound_kwh", "exceedance_kwh")])
    print(f"Floor 6 screening: {len(ix)} hours in {starts.sum()} episodes; first case median {q[i,1]:.2f} kWh.")


def floor4():
    source = SAVED / "r12_audit"
    per_window, budget = comparison(source, SAVED / "r24_audit/audit.json")
    assert_close(
        budget, pd.read_csv(SAVED / "r15_audit/floor4_interval_by_budget.csv", index_col=["Days", "Mode"]),
    )
    by_method = per_window.pivot(index=["Days", "Window"], columns="Mode", values="RMSE (kWh)")
    paired = pd.read_csv(SAVED / "r25_audit/floor4_budget_paired_rmse.csv").set_index("days")
    for day, row in paired.iterrows():
        scores = by_method.loc[day]
        delta = scores.scratch - scores.transfer
        hw = t.ppf(.975, len(delta)-1)*delta.std()/np.sqrt(len(delta))
        np.testing.assert_allclose(
            [scores.scratch.mean(), scores.scratch.std(), scores.transfer.mean(),
             scores.transfer.std(), delta.mean(), delta.mean()-hw, delta.mean()+hw],
            row[["scratch_mean", "scratch_sd", "transfer_mean", "transfer_sd",
                 "paired_mean", "paired_low", "paired_high"]].to_numpy(dtype=float),
        )
    flags = pd.read_csv(SAVED / "r21_audit/floor4_screening_by_budget.csv", index_col=["Days", "Mode"])
    np.testing.assert_allclose((100-budget["PICP (%)"])*1953/100, flags["Flagged hours"], atol=1e-8)
    print("Floor 4: 40 matched pairs, interval scores, flags and paired confidence intervals verified.")


def main():
    source_benchmark()
    screening()
    floor4()
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        originals = SAVED / "r12_audit"
        multi = SAVED / "r13_audit"
        run(ROOT, originals, out, lstm_runs=multi)
        assert_close(pd.read_csv(out/"matched_scores.csv"), pd.read_csv(multi/"matched_scores.csv"))
        audited = [audit_floor(floor, out) for floor in (6, 4)]
        assert audited == json.loads((originals / "input_audit.json").read_text())
    manifest = json.loads((SAVED / "r24_audit/floor6_seed42_source.json").read_text())
    assert manifest["checkpoint_sha256"] == sha256(
        (SAVED / "r12_audit/one_step/CNN-LSTM/42/model.keras").read_bytes()
    ).hexdigest()
    figures = SAVED / "figures"
    files = json.loads((figures / "manifest.json").read_text())
    assert len(files) == 21
    for row in files:
        assert row["sha256"] == sha256((figures / row["file"]).read_bytes()).hexdigest()
    print("Verified the forecast-time input audit, matched multi-horizon scores, checkpoint, and figure digests.")


if __name__ == "__main__":
    main()
