from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import warnings
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
import setuptools  # noqa: F401 - makes setuptools._distutils available before TF import.
import tensorflow as tf
from meteostat import Base, Hourly, Point
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Add,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    LayerNormalization,
    LSTM,
    MultiHeadAttention,
)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Floor6.csv"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
PER_SEED_PATH = METRICS_DIR / "probabilistic_one_step_five_seed_per_seed.csv"
SUMMARY_PATH = METRICS_DIR / "probabilistic_one_step_five_seed_summary.csv"
QUANTILES = np.array([0.05, 0.50, 0.95], dtype=np.float32)
WEATHER_LOCATION = Point(13.7563, 100.5018)


def setup_environment() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ["SSL_CERT_FILE"] = certifi.where()
    ssl._create_default_https_context = lambda: ssl.create_default_context(
        cafile=certifi.where()
    )
    Base.cache_dir = str((PROJECT_ROOT / ".meteostat").resolve())
    Path(Base.cache_dir).mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)


def create_sequences(features: np.ndarray, target: np.ndarray, time_steps: int):
    x_seq, y_seq = [], []
    for i in range(len(features) - time_steps):
        x_seq.append(features[i : i + time_steps])
        y_seq.append(target[i + time_steps])
    return np.asarray(x_seq), np.asarray(y_seq)


def aggregate_hourly_sensor_mean(df_floor, sensor_columns, feature_name):
    if not sensor_columns:
        return pd.Series(
            np.nan, index=df_floor.resample("h").mean().index, name=feature_name
        )

    hourly_sensor_frame = df_floor[sensor_columns].resample("h").mean()
    sensor_values = hourly_sensor_frame.to_numpy(dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        aggregated = np.nanmean(sensor_values, axis=1)

    aggregated[np.all(np.isnan(sensor_values), axis=1)] = np.nan
    return pd.Series(aggregated, index=hourly_sensor_frame.index, name=feature_name)


def fetch_hourly_weather(hourly_index):
    weather_df = Hourly(
        WEATHER_LOCATION,
        hourly_index.min().to_pydatetime(),
        hourly_index.max().to_pydatetime(),
    ).fetch()

    weather_columns = ["temp", "rhum", "wspd"]
    missing_weather_columns = [
        col for col in weather_columns if col not in weather_df.columns
    ]
    if missing_weather_columns:
        raise ValueError(
            f"Weather data is missing expected columns: {missing_weather_columns}"
        )

    weather_df = weather_df[weather_columns].copy()
    if getattr(weather_df.index, "tz", None) is not None:
        weather_df.index = weather_df.index.tz_convert("Asia/Bangkok").tz_localize(None)
    weather_df = weather_df.reindex(hourly_index)
    weather_df = weather_df.interpolate(method="time").ffill().bfill()
    weather_df.rename(
        columns={
            "temp": "Outdoor_Temp",
            "rhum": "Outdoor_RH",
            "wspd": "Outdoor_WindSpeed",
        },
        inplace=True,
    )
    return weather_df


def build_hourly_floor_dataframe(raw_floor_df):
    df_floor = raw_floor_df.copy()
    df_floor["Date"] = pd.to_datetime(df_floor["Date"])
    df_floor.set_index("Date", inplace=True)

    energy_columns = [col for col in df_floor.columns if col.endswith("(kW)")]
    df_energy = df_floor[energy_columns].copy()
    df_energy.ffill(inplace=True)
    df_energy.bfill(inplace=True)

    df_energy["Total_kW"] = df_energy.sum(axis=1)
    df_hourly = df_energy[["Total_kW"]].resample("h").mean()
    df_hourly.rename(columns={"Total_kW": "Total_kWh"}, inplace=True)

    weather_df = fetch_hourly_weather(df_hourly.index)

    indoor_temp_columns = [col for col in df_floor.columns if col.endswith("(degC)")]
    indoor_rh_columns = [col for col in df_floor.columns if col.endswith("(RH%)")]
    indoor_lux_columns = [col for col in df_floor.columns if col.endswith("(lux)")]

    indoor_features_df = pd.DataFrame(index=df_hourly.index)
    indoor_features_df["Indoor_Temp_Avg"] = aggregate_hourly_sensor_mean(
        df_floor, indoor_temp_columns, "Indoor_Temp_Avg"
    )
    indoor_features_df["Indoor_RH_Avg"] = aggregate_hourly_sensor_mean(
        df_floor, indoor_rh_columns, "Indoor_RH_Avg"
    )
    indoor_features_df["Indoor_Lux_Avg"] = aggregate_hourly_sensor_mean(
        df_floor, indoor_lux_columns, "Indoor_Lux_Avg"
    )

    indoor_features_df["Indoor_Temp_mask"] = (
        indoor_features_df["Indoor_Temp_Avg"].notna().astype(int)
    )
    indoor_features_df["Indoor_RH_mask"] = (
        indoor_features_df["Indoor_RH_Avg"].notna().astype(int)
    )
    indoor_features_df["Indoor_Lux_mask"] = (
        indoor_features_df["Indoor_Lux_Avg"].notna().astype(int)
    )

    indoor_features_df["Indoor_Temp_Avg"] = indoor_features_df[
        "Indoor_Temp_Avg"
    ].fillna(0.0)
    indoor_features_df["Indoor_RH_Avg"] = indoor_features_df[
        "Indoor_RH_Avg"
    ].fillna(0.0)
    indoor_features_df["Indoor_Lux_Avg"] = indoor_features_df[
        "Indoor_Lux_Avg"
    ].fillna(0.0)

    df_hourly = df_hourly.join(weather_df, how="left")
    df_hourly = df_hourly.join(indoor_features_df, how="left")
    return df_hourly


def create_features(df):
    df = df.copy()
    df["Hour"] = df.index.hour
    df["DayOfWeek"] = df.index.dayofweek
    df["Month"] = df.index.month
    df["WeekOfYear"] = df.index.isocalendar().week.astype(int)
    df["IsWeekend"] = (df.index.dayofweek >= 5).astype(int)
    return df


def encode_cyclical(df, col, max_val):
    df[col + "_sin"] = np.sin(2 * np.pi * df[col] / max_val)
    df[col + "_cos"] = np.cos(2 * np.pi * df[col] / max_val)
    return df


def prepare_one_step_data():
    raw = pd.read_csv(DATA_PATH)
    df_hourly = build_hourly_floor_dataframe(raw)

    n_total = len(df_hourly)
    train_end_idx = int(n_total * 0.70)
    val_end_idx = int(n_total * 0.85)

    train_df = df_hourly.iloc[:train_end_idx].copy()
    val_df = df_hourly.iloc[train_end_idx:val_end_idx].copy()
    test_df = df_hourly.iloc[val_end_idx:].copy()

    iso_forest = IsolationForest(contamination=0.01, random_state=42)
    train_df["outlier"] = iso_forest.fit_predict(train_df[["Total_kWh"]])
    val_df["outlier"] = iso_forest.predict(val_df[["Total_kWh"]])
    test_df["outlier"] = iso_forest.predict(test_df[["Total_kWh"]])

    capping_value = train_df["Total_kWh"].quantile(0.995)
    train_df["Total_kWh"] = np.where(
        train_df["outlier"] == -1, capping_value, train_df["Total_kWh"]
    )

    train_df.drop(columns=["outlier"], inplace=True)
    val_df.drop(columns=["outlier"], inplace=True)
    test_df.drop(columns=["outlier"], inplace=True)

    for name in ["Hour", "DayOfWeek", "Month", "WeekOfYear"]:
        max_val = {"Hour": 24, "DayOfWeek": 7, "Month": 12, "WeekOfYear": 52}[name]
        train_df = encode_cyclical(create_features(train_df) if name == "Hour" else train_df, name, max_val)
        val_df = encode_cyclical(create_features(val_df) if name == "Hour" else val_df, name, max_val)
        test_df = encode_cyclical(create_features(test_df) if name == "Hour" else test_df, name, max_val)

    holidays = pd.to_datetime(
        [
            "2018-07-27",
            "2018-07-30",
            "2018-08-13",
            "2018-10-23",
            "2018-12-05",
            "2018-12-10",
            "2018-12-31",
            "2019-01-01",
            "2019-02-19",
            "2019-04-08",
            "2019-04-13",
            "2019-04-14",
            "2019-04-15",
            "2019-05-06",
            "2019-05-18",
            "2019-07-16",
            "2019-07-28",
            "2019-08-12",
            "2019-10-14",
            "2019-10-23",
            "2019-12-05",
            "2019-12-10",
            "2019-12-31",
        ]
    )
    train_df["IsHoliday"] = train_df.index.normalize().isin(holidays).astype(int)
    val_df["IsHoliday"] = val_df.index.normalize().isin(holidays).astype(int)
    test_df["IsHoliday"] = test_df.index.normalize().isin(holidays).astype(int)

    feature_columns = [
        "Hour_sin",
        "Hour_cos",
        "DayOfWeek_sin",
        "DayOfWeek_cos",
        "Month_sin",
        "Month_cos",
        "WeekOfYear_sin",
        "WeekOfYear_cos",
        "IsWeekend",
        "IsHoliday",
        "Outdoor_Temp",
        "Outdoor_RH",
        "Outdoor_WindSpeed",
        "Indoor_Temp_Avg",
        "Indoor_RH_Avg",
        "Indoor_Lux_Avg",
        "Indoor_Temp_mask",
        "Indoor_RH_mask",
        "Indoor_Lux_mask",
        "Total_kWh",
    ]

    scaler_features = MinMaxScaler()
    scaler_target = MinMaxScaler()

    x_train = scaler_features.fit_transform(train_df[feature_columns])
    y_train = scaler_target.fit_transform(train_df[["Total_kWh"]]).ravel()
    x_val = scaler_features.transform(val_df[feature_columns])
    y_val = scaler_target.transform(val_df[["Total_kWh"]]).ravel()
    x_test = scaler_features.transform(test_df[feature_columns])
    y_test = scaler_target.transform(test_df[["Total_kWh"]]).ravel()

    time_steps = 24
    x_train_seq, y_train_seq = create_sequences(x_train, y_train, time_steps)
    x_val_seq, y_val_seq = create_sequences(x_val, y_val, time_steps)
    x_test_seq, y_test_seq = create_sequences(x_test, y_test, time_steps)
    return x_train_seq, y_train_seq, x_val_seq, y_val_seq, x_test_seq, y_test_seq, scaler_target


@tf.keras.utils.register_keras_serializable(package="EnergyAI")
def quantile_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    if y_true.shape.rank == 1:
        y_true = tf.expand_dims(y_true, axis=-1)
    if y_true.shape.rank is not None and y_pred.shape.rank is not None:
        if y_true.shape.rank == y_pred.shape.rank - 1:
            y_true = tf.expand_dims(y_true, axis=-1)
    else:
        y_true = tf.cond(
            tf.equal(tf.rank(y_true), tf.rank(y_pred) - 1),
            lambda: tf.expand_dims(y_true, axis=-1),
            lambda: y_true,
        )

    quantiles = tf.constant([0.05, 0.50, 0.95], dtype=tf.float32)
    error = y_true - y_pred
    loss = tf.maximum(quantiles * error, (quantiles - 1.0) * error)
    loss = tf.reduce_mean(loss, axis=-1)

    if loss.shape.rank is not None and loss.shape.rank > 1:
        loss = tf.reduce_mean(loss, axis=list(range(1, loss.shape.rank)))
    elif loss.shape.rank is None:
        reduce_axes = tf.range(1, tf.rank(loss))
        loss = tf.cond(
            tf.size(reduce_axes) > 0,
            lambda: tf.reduce_mean(loss, axis=reduce_axes),
            lambda: loss,
        )
    return loss


class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.pos_encoding = self.create_positional_encoding(max_len, d_model)

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model, "max_len": self.max_len})
        return config

    @staticmethod
    def get_angles(pos, i, d_model):
        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
        return pos * angle_rates

    def create_positional_encoding(self, position, d_model):
        angle_rads = self.get_angles(
            np.arange(position)[:, np.newaxis],
            np.arange(d_model)[np.newaxis, :],
            d_model,
        )
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        return tf.cast(angle_rads[np.newaxis, ...], dtype=tf.float32)

    def call(self, inputs):
        return inputs + self.pos_encoding[:, : tf.shape(inputs)[1], :]


def build_lstm(input_shape):
    model = Sequential(name="Baseline_LSTM")
    model.add(Input(shape=input_shape))
    model.add(LSTM(units=200, return_sequences=True))
    model.add(Dropout(0.20))
    model.add(LSTM(units=100, return_sequences=False))
    model.add(Dropout(0.20))
    model.add(Dense(3, name="quantile_output"))
    model.compile(optimizer=Adam(learning_rate=0.001), loss=quantile_loss)
    return model


def build_cnn_lstm(input_shape):
    model = Sequential(name="CNN_LSTM_Champion_One_Step")
    model.add(Input(shape=input_shape))
    model.add(Conv1D(filters=96, kernel_size=3, activation="relu", padding="same"))
    model.add(LSTM(200, return_sequences=True))
    model.add(Dropout(0.40))
    model.add(LSTM(100, return_sequences=False))
    model.add(Dropout(0.40))
    model.add(Dense(3, name="quantile_output"))
    model.compile(optimizer=Adam(learning_rate=0.001), loss=quantile_loss)
    return model


def build_transformer(input_shape):
    inputs = Input(shape=input_shape)
    x = Dense(64)(inputs)
    x = PositionalEncoding(64)(x)

    for _ in range(2):
        attention_output = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
        attention_output = Dropout(0.20)(attention_output)
        x = Add()([x, attention_output])
        x = LayerNormalization(epsilon=1e-6)(x)

        ffn_output = Dense(256, activation="relu")(x)
        ffn_output = Dense(64)(ffn_output)
        ffn_output = Dropout(0.20)(ffn_output)
        x = Add()([x, ffn_output])
        x = LayerNormalization(epsilon=1e-6)(x)

    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.20)(x)
    outputs = Dense(3, name="quantile_output")(x)
    model = Model(inputs=inputs, outputs=outputs, name="Transformer")
    model.compile(optimizer=Adam(learning_rate=5e-4), loss=quantile_loss)
    return model


def pinball_loss_kwh(y_true, y_pred):
    errors = y_true[:, None] - y_pred
    losses = np.maximum(QUANTILES * errors, (QUANTILES - 1.0) * errors)
    return float(np.mean(losses))


def evaluate_predictions(model_name, seed, y_true_scaled, y_pred_scaled, scaler_target, training_time_s):
    y_pred = scaler_target.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(
        y_pred_scaled.shape
    )
    y_true = scaler_target.inverse_transform(y_true_scaled.reshape(-1, 1)).ravel()
    q05, q50, q95 = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2]
    lower = np.minimum(q05, q95)
    upper = np.maximum(q05, q95)
    rmse = float(np.sqrt(mean_squared_error(y_true, q50)))
    mae = float(mean_absolute_error(y_true, q50))
    r2 = float(r2_score(y_true, q50))
    mean_observed = float(np.mean(y_true))
    return {
        "Model": model_name,
        "Seed": int(seed),
        "Mean Pinball Loss (kWh)": pinball_loss_kwh(y_true, y_pred),
        "RMSE (kWh)": rmse,
        "MAE (kWh)": mae,
        "R-squared": r2,
        "CV(RMSE) (%)": float((rmse / mean_observed) * 100),
        "PICP (%)": float(np.mean((y_true >= lower) & (y_true <= upper)) * 100),
        "MPIW (kWh)": float(np.mean(upper - lower)),
        "Training Time (s)": float(training_time_s),
    }


def train_one(model_name, builder, seed, data):
    x_train, y_train, x_val, y_val, x_test, y_test, scaler_target = data
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = builder((x_train.shape[1], x_train.shape[2]))
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5, min_lr=1e-5),
    ]
    start = time.time()
    history = model.fit(
        x_train,
        y_train,
        epochs=100,
        batch_size=64,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=0,
    )
    training_time_s = time.time() - start
    y_pred_scaled = model.predict(x_test, verbose=0)
    row = evaluate_predictions(
        model_name, seed, y_test, y_pred_scaled, scaler_target, training_time_s
    )
    row["Epochs"] = len(history.history.get("loss", []))
    row["Final Val Loss"] = float(history.history.get("val_loss", [np.nan])[-1])
    return row


def summarize(per_seed_df):
    metric_cols = [
        "Mean Pinball Loss (kWh)",
        "RMSE (kWh)",
        "MAE (kWh)",
        "R-squared",
        "CV(RMSE) (%)",
        "PICP (%)",
        "MPIW (kWh)",
        "Training Time (s)",
        "Epochs",
    ]
    rows = []
    for model, group in per_seed_df.groupby("Model", sort=False):
        row = {"Model": model, "Runs": int(len(group))}
        for col in metric_cols:
            row[f"{col} Mean"] = float(group[col].mean())
            row[f"{col} SD"] = float(group[col].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seeds", default="42,43,44,45,46")
    args = parser.parse_args()

    setup_environment()
    data = prepare_one_step_data()
    print(
        json.dumps(
            {
                "X_train": list(data[0].shape),
                "X_val": list(data[2].shape),
                "X_test": list(data[4].shape),
            }
        )
    )
    if args.prepare_only:
        return

    seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]
    builders = [
        ("LSTM", build_lstm),
        ("CNN-LSTM", build_cnn_lstm),
        ("Transformer", build_transformer),
    ]

    if args.force or not PER_SEED_PATH.exists():
        per_seed_df = pd.DataFrame()
    else:
        per_seed_df = pd.read_csv(PER_SEED_PATH)

    done = set()
    if not per_seed_df.empty:
        done = set(zip(per_seed_df["Model"], per_seed_df["Seed"].astype(int)))

    rows = per_seed_df.to_dict("records") if not per_seed_df.empty else []
    for model_name, builder in builders:
        for seed in seeds:
            if (model_name, seed) in done:
                print(f"Skipping completed {model_name} seed {seed}")
                continue
            print(f"Training {model_name} seed {seed}")
            row = train_one(model_name, builder, seed, data)
            print(json.dumps(row, indent=2))
            rows.append(row)
            pd.DataFrame(rows).to_csv(PER_SEED_PATH, index=False)
            summary = summarize(pd.DataFrame(rows))
            summary.to_csv(SUMMARY_PATH, index=False)
            print(f"Updated {PER_SEED_PATH}")
            print(f"Updated {SUMMARY_PATH}")


if __name__ == "__main__":
    raise SystemExit("Use pipeline/rerun_r12_forecasts.py for the weather-disabled benchmark.")
