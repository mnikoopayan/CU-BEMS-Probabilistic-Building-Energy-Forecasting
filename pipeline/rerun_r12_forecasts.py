from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_one_step_five_seed_benchmark as original


WEATHER = ("Outdoor_Temp", "Outdoor_RH", "Outdoor_WindSpeed")
HORIZONS = np.array([1, 3, 6, 12, 24])
BUILDERS = {
    "CNN-LSTM": original.build_cnn_lstm,
    "LSTM": original.build_lstm,
    "Transformer": original.build_transformer,
}


def hourly_without_weather(raw):
    raw = raw.set_index(pd.to_datetime(raw["Date"], format="mixed"))
    power = raw.loc[:, raw.columns.str.endswith("(kW)")].ffill()
    if power.isna().any().any():
        raise ValueError("A power channel has no past sample at the start of the series")
    hourly = power.sum(axis=1).resample("h").mean().to_frame("Total_kWh")
    for name in WEATHER:
        hourly[name] = 0.0
    for quantity, suffix in (("Temp", "(degC)"), ("RH", "(RH%)"), ("Lux", "(lux)")):
        columns = raw.columns[raw.columns.str.endswith(suffix)].tolist()
        average = original.aggregate_hourly_sensor_mean(raw, columns, f"Indoor_{quantity}_Avg")
        hourly[f"Indoor_{quantity}_Avg"] = average.fillna(0.0)
        hourly[f"Indoor_{quantity}_mask"] = average.notna().astype(int)
    return hourly


def prepare():
    with patch.object(original, "build_hourly_floor_dataframe", hourly_without_weather):
        data = original.prepare_one_step_data()
    assert [len(data[i]) for i in (0, 2, 4)] == [8016, 1699, 1699]
    for features in data[0:6:2]:
        assert np.isfinite(features).all() and np.count_nonzero(features[:, :, 10:13]) == 0
    return data


def multi_arrays(data):
    arrays = []
    for x, y in zip(data[0:6:2], data[1:6:2]):
        n = len(y) - HORIZONS[-1] + 1
        arrays.extend([x[:n], y[np.arange(n)[:, None] + HORIZONS - 1]])
    assert [len(arrays[i]) for i in (0, 2, 4)] == [7993, 1676, 1676]
    return *arrays, data[-1]


def train(architecture, seed, data, out, *, multi=False):
    tf = original.tf
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    x_train, y_train, x_val, y_val, x_test, y_test, scaler = data
    model = BUILDERS[architecture](x_train.shape[1:])
    if multi:
        head = tf.keras.layers.Dense(len(HORIZONS) * 3, name="multi_head")(model.layers[-2].output)
        outputs = tf.keras.layers.Reshape((len(HORIZONS), 3))(head)
        model = tf.keras.Model(model.inputs, outputs)
        model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss=original.quantile_loss)
    history = model.fit(
        x_train, y_train, epochs=100, batch_size=64, validation_data=(x_val, y_val),
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5, min_lr=1e-5),
        ],
        verbose=2,
    )
    started = time.perf_counter()
    predicted = model.predict(x_test, verbose=0)
    inference_seconds = time.perf_counter() - started
    if multi:
        metrics = [
            {
                "Horizon (hours)": int(horizon),
                **original.evaluate_predictions(architecture, seed, y_test[:, j], predicted[:, j], scaler, 0),
            }
            for j, horizon in enumerate(HORIZONS)
        ]
    else:
        metrics = [original.evaluate_predictions(architecture, seed, y_test, predicted, scaler, 0)]
    for row in metrics:
        row.pop("Training Time (s)")
        row["Epochs"] = len(history.epoch)
        row["Inference Time (s)"] = inference_seconds
        row["Input policy"] = "BEMS and calendar, constant weather slots"
    origin = pd.date_range("2019-08-12 19:00", periods=len(x_test), freq="h")
    inv = lambda values: scaler.inverse_transform(values.reshape(-1, 1)).reshape(values.shape)
    np.savez_compressed(
        out / "predictions.npz",
        origin=origin.to_numpy(), actual=inv(y_test), predicted=inv(predicted),
        horizons=HORIZONS if multi else [1],
    )
    model.save(out / "model.keras")
    pd.DataFrame(history.history).to_csv(out / "history.csv", index_label="epoch")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("METRICS", json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--architectures", nargs="+", choices=list(BUILDERS), default=list(BUILDERS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 47)))
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        original.tf.config.set_visible_devices([], "GPU")
        original.tf.config.threading.set_intra_op_parallelism_threads(4)
        original.tf.config.threading.set_inter_op_parallelism_threads(2)
    data = prepare()
    if args.multi:
        data = multi_arrays(data)
    for architecture in args.architectures:
        for seed in args.seeds:
            folder = "multi" if args.multi else "one_step"
            out = args.out / folder / architecture / str(seed)
            out.mkdir(parents=True, exist_ok=True)
            if (out / "metrics.json").exists():
                continue
            print(f"Training {folder} {architecture} seed {seed}", flush=True)
            train(architecture, seed, data, out, multi=args.multi)


if __name__ == "__main__":
    main()
