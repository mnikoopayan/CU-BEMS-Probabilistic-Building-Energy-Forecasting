from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from audit_r12_input_availability import ROOT, split_bounds
from paths import FEATURE_ORDER, SAVED
from rerun_r12_forecasts import WEATHER, hourly_without_weather, original


def load_protocol():
    script = ROOT / "scripts" / "run_few_shot_protocol_search.py"
    spec = importlib.util.spec_from_file_location("r12_original_transfer", script)
    protocol = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = protocol
    spec.loader.exec_module(protocol)
    assert protocol.FEATURE_COLUMNS == FEATURE_ORDER
    assert protocol.FEATURE_COLUMNS[10:13] == list(WEATHER)
    return protocol


def prepare_target(protocol):
    raw = pd.read_csv(ROOT / "data" / "raw" / "Floor4.csv")
    hourly = hourly_without_weather(raw)
    blocks = tuple(hourly.iloc[a:b].copy() for a, b in split_bounds(len(hourly)).values())
    assert [len(block) for block in blocks] == [9223, 1976, 1977]
    return protocol.apply_feature_engineering(*blocks, protocol.HOLIDAYS)


def evaluate(protocol, blocks, starts, source, out, params):
    tf = original.tf
    train_pool, validation, test = blocks
    preprocess = protocol.PreprocessSpec("family_standard", "standard", family_aware=True)
    optimization = protocol.OptimizationSpec("small_batch_longer_patience", 5e-4, 32, 12, None)
    loss = protocol.LossSpec("weighted_median_quantile", "weighted")
    for _, row in starts.iterrows():
        days, window, start = (int(row[name]) for name in ("Training Days", "Window Index", "Window Start"))
        destination = out / f"{days}d_{window:02d}.npz"
        if destination.exists():
            continue
        block = train_pool.iloc[start : start + days * 24 + 24].copy()
        x, y, xv, yv, xt, yt, scaler = protocol.prepare_window_splits(
            preprocess, block, validation, test, train_pool_df=train_pool
        )
        assert len(y) == days * 24 and len(yt) == 1953
        assert np.count_nonzero(xt[:, :, 10:13]) == 0
        data = {}
        for mode in ("scratch", "transfer"):
            tf.keras.backend.clear_session()
            seed = protocol.stable_seed("strict_primary", preprocess.name, "last_two_blocks", optimization.name, loss.name, days, window, mode)
            print(f"Floor 4 {mode}: {days} days, window {window}", flush=True)
            if mode == "scratch":
                model = protocol.train_scratch_model(params, x.shape[1:], x, y, xv, yv, optimization, loss, run_seed=seed)
            else:
                model = protocol.train_transfer_model(source, params, x.shape[1:], x, y, xv, yv, optimization, loss, "last_two_blocks", run_seed=seed)
            pred = model.predict(xt, verbose=0)
            data[mode] = scaler.inverse_transform(pred.reshape(-1, 1)).reshape(pred.shape)
        np.savez_compressed(
            destination, day=days, window=window, start=start, origin=test.index[24:].to_numpy(),
            actual=scaler.inverse_transform(yt.reshape(-1, 1)).ravel(), **data,
        )
        print(f"Saved {destination.name}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--window", nargs=2, type=int, metavar=("DAYS", "WINDOW"),
                        help="Run one paired window for a smoke test instead of all 40.")
    args = parser.parse_args()
    path = args.path.resolve()
    if path.is_relative_to(SAVED):
        parser.error("Write new predictions outside the published outputs.")
    weights = SAVED / "r12_audit/one_step/CNN-LSTM/42/model.keras"
    protocol = load_protocol()
    blocks = prepare_target(protocol)
    source, params, _ = protocol.load_source_champion(weights, SAVED / "r24_audit/floor6_seed42_source.json")
    starts = pd.read_csv(ROOT / "outputs" / "metrics" / "strict_best_recipe_per_window_test.csv")
    assert len(starts) == 40 and not starts.duplicated(["Training Days", "Window Index"]).any()
    if args.window:
        days, window = args.window
        starts = starts[(starts["Training Days"] == days) & (starts["Window Index"] == window)]
        if len(starts) != 1:
            parser.error("Unknown budget/window pair.")
    out = path / "floor4_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    evaluate(protocol, blocks, starts, source, out, params)


if __name__ == "__main__":
    main()
