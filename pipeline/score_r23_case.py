from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from rerun_r12_forecasts import original, prepare
from paths import FEATURE_ORDER as NAMES, SAVED


WORK = SAVED
AUDIT = WORK / "r12_audit"
SAMPLE_COUNT = 16384
SHAP_SEEDS = (42, 43)


def end_use(stamp, actual, out):
    split = json.loads((AUDIT / "input_audit.json").read_text())[0]
    assert split["floor"] == 6
    train = split["partitions"]["train"]
    cols = pd.read_csv(original.DATA_PATH, nrows=0).columns
    groups = {k: [c for c in cols if f"_{k}" in c and c.endswith("(kW)")]
              for k in ("AC", "Light", "Plug")}
    power_cols = sum(groups.values(), [])
    assert len(power_cols) == len(set(power_cols)) == split["power_channels"]
    assert set(power_cols) == set(cols[cols.str.endswith("(kW)")])
    raw = pd.read_csv(original.DATA_PATH, usecols=["Date", *power_cols])
    raw.index = pd.to_datetime(raw.pop("Date"), format="mixed")
    assert raw.index.is_unique and raw.index.is_monotonic_increasing
    power = raw.loc[raw.index < stamp + pd.Timedelta(hours=1)].ffill()
    assert not power.isna().any().any()
    channels = pd.DataFrame({k: power[c].sum(axis=1).resample("h").mean()
                             for k, c in groups.items()})
    case = channels.loc[stamp]
    np.testing.assert_allclose(case.sum(), actual, rtol=0, atol=1e-8)
    n_minutes = int((raw.index.floor("h") == stamp).sum())
    raw_case = raw.loc[stamp:stamp + pd.Timedelta(minutes=59)]
    assert n_minutes == len(raw_case) == 60 and not raw_case.isna().any().any()
    training_hours = channels.loc[train["from"]:train["through"]]
    assert len(training_hours) == train["hours"]
    matched = training_hours.loc[(training_hours.index.dayofweek < 5) &
                                 (training_hours.index.hour == stamp.hour)]
    assert stamp.dayofweek < 5 and not matched.isna().any().any()
    matched.to_csv(out / "weekday_training_end_use_kwh.csv", index_label="Hour start (Bangkok)")
    return {
        "recorded_kwh": case.to_dict(),
        "train_comparable_hours": len(matched),
        "train_begin": train["from"],
        "train_end": train["through"],
        "train_median_kwh": matched.median().to_dict(),
        "train_p95_kwh": matched.quantile(.95).to_dict(),
        "train_pct_zero": 100 * (matched == 0).mean(),
        "train_count_at_least_case": matched.ge(case).sum().to_dict(),
    }


def verify_case():
    saved = AUDIT / "one_step/CNN-LSTM/42"
    with np.load(saved / "predictions.npz") as data:
        actual, predicted, origin = (data[k] for k in ("actual", "predicted", "origin"))
        np.testing.assert_array_equal(data["horizons"], [1])
    assert actual.shape == (1699,) and predicted.shape == (1699, 3)
    lower = np.minimum(predicted[:, 0], predicted[:, 2])
    upper = np.maximum(predicted[:, 0], predicted[:, 2])
    flags = np.flatnonzero((actual < lower) | (actual > upper))
    first = int(flags[0])
    archive = json.loads((AUDIT / "screening.json").read_text())
    stamp = pd.Timestamp(origin[first])
    assert first == archive["first_flag_index"] and str(stamp) == archive["first_flag"]
    assert len(flags) == archive["count"] == 154 and actual[first] > upper[first] == predicted[first, 2]
    np.testing.assert_allclose([actual[first], upper[first]], [archive["first_actual"], archive["first_upper"]])
    return saved, stamp, first, actual, predicted, float(upper[first])


def attribution(saved, idx, actual, archived_pred):
    tf = original.tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model_path = saved / "model.keras"
    manifest = json.loads((WORK / "r24_audit/floor6_seed42_source.json").read_text())
    assert manifest["feature_order"] == NAMES and manifest["weather_policy"] == "constant_zero"
    assert sha256(model_path.read_bytes()).hexdigest() == manifest["checkpoint_sha256"]
    x_train, _, _, _, x_test, y_test, scaler = prepare()
    inverse = lambda values: scaler.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()
    np.testing.assert_allclose(inverse(y_test), actual, atol=1e-8, rtol=0)
    # Load weights into the original builder without deserializing newer Keras metadata.
    model = original.build_cnn_lstm(x_train.shape[1:])
    model.load_weights(model_path)
    x = x_test[idx:idx + 1].astype(np.float32)
    np.testing.assert_allclose(inverse(model(x, training=False)).ravel(), archived_pred[idx], atol=5e-5, rtol=0)
    check = np.arange(0, len(x_test), 71)
    np.testing.assert_allclose(
        inverse(model(x_test[check].astype(np.float32), training=False)).reshape(-1, 3),
        archived_pred[check], atol=1e-4, rtol=1e-5,
    )
    sequence = tf.keras.Input(shape=x_train.shape[1:])
    # Attribute the bound used by the screening rule, even if its quantiles cross on a path.
    upper = tf.keras.layers.Lambda(
        lambda q: tf.maximum(q[:, :1], q[:, 2:3]), output_shape=(1,), name="screening_upper_bound",
    )(model(sequence))
    bound_model = tf.keras.Model(sequence, upper)
    rng = np.random.default_rng(42)
    background_rows = rng.choice(len(x_train), 100, replace=False)
    background = x_train[background_rows].astype(np.float32)
    baseline = float(inverse(bound_model(background, training=False)).mean())
    screen = float(inverse(bound_model(x, training=False))[0])
    np.testing.assert_allclose(screen, archived_pred[idx, 2], atol=5e-5, rtol=0)
    explainer = shap.GradientExplainer(bound_model, background, batch_size=128)

    def at(seed):
        raw = np.asarray(explainer.shap_values(x, nsamples=SAMPLE_COUNT, rseed=seed))
        assert raw.shape in (x.shape, (*x.shape, 1)) and np.isfinite(raw).all()
        values = raw.reshape(x.shape).sum(axis=(0, 1)) / scaler.scale_[0]
        np.testing.assert_allclose(values[10:13], 0, rtol=0, atol=1e-8)
        print(f"Seed {seed}: reconstruction gap {screen - baseline - values.sum():.5f} kWh", flush=True)
        return values

    first, repeat, second = [at(seed) for seed in (42, 42, 43)]
    np.testing.assert_allclose(first, repeat, rtol=0, atol=1e-7)
    dominant = np.argsort(np.abs(first))[-3:]
    assert set(dominant) == set(np.argsort(np.abs(second))[-3:])
    assert (np.sign(first[dominant]) == np.sign(second[dominant])).all()
    assert np.max(np.abs(first[dominant] - second[dominant])) <= .5
    estimates = np.stack([first, second])
    residuals = screen - baseline - estimates.sum(axis=1)
    assert np.max(np.abs(residuals)) < .5
    averaged = estimates.mean(axis=0)
    print(dict(zip(NAMES, averaged)), flush=True)
    return {
        "background_mean_bound_kwh": baseline,
        "reproduced_bound_kwh": screen,
        "background_count": len(background),
        "background_seed": 42,
        "shap_nsamples_per_seed": SAMPLE_COUNT,
        "shap_seeds": list(SHAP_SEEDS),
        "shap_version": shap.__version__,
        "tensorflow_version": tf.__version__,
        "residual_kwh_per_seed": residuals.tolist(),
        "attribution_kwh": dict(zip(NAMES, averaged.tolist(), strict=True)),
        "attributions_kwh_per_seed": estimates.tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    saved, stamp, idx, actual, predicted, bound = verify_case()
    summary = {"case_bangkok": str(stamp), "case_index": idx, "observed_kwh": float(actual[idx]),
               "bound_kwh": bound, "exceedance_kwh": float(actual[idx] - bound),
               **end_use(stamp, actual[idx], out)}
    summary["train_pct_zero"] = summary["train_pct_zero"].to_dict()
    print(json.dumps(summary, indent=2), flush=True)
    summary.update(attribution(saved, idx, actual, predicted))
    (out / "verified_case.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
