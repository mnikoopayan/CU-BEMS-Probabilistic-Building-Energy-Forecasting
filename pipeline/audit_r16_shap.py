from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import shap

from rerun_r12_forecasts import original, prepare
from paths import FEATURE_ORDER as NAMES, SAVED


WORK = SAVED


def global_attributions(out):
    tf = original.tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    x_train, _, _, _, x_test, y_test, scaler = prepare()
    audit = WORK / "r12_audit"
    folder = audit / "one_step/CNN-LSTM/42"
    manifest = json.loads((WORK / "r24_audit/floor6_seed42_source.json").read_text())
    assert manifest["feature_order"] == NAMES
    checkpoint = folder / "model.keras"
    assert sha256(checkpoint.read_bytes()).hexdigest() == manifest["checkpoint_sha256"]
    model = original.build_cnn_lstm(x_train.shape[1:])
    model.load_weights(checkpoint)
    rng = np.random.default_rng(42)
    train_idx = rng.choice(len(x_train), 100, replace=False)
    test_idx = rng.choice(len(x_test), 200, replace=False)
    background = x_train[train_idx].astype(np.float32)
    test = x_test[test_idx].astype(np.float32)
    inverse = lambda values: scaler.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()
    with np.load(folder / "predictions.npz") as saved:
        np.testing.assert_allclose(inverse(y_test)[test_idx], saved["actual"][test_idx], rtol=0, atol=1e-8)
        predicted = inverse(model(test, training=False)).reshape(-1, 3)
        np.testing.assert_allclose(predicted, saved["predicted"][test_idx], rtol=1e-5, atol=1e-4)
    input_sequence = tf.keras.Input(shape=x_train.shape[1:])
    median = tf.keras.layers.Lambda(
        lambda q: q[:, 1:2], output_shape=(1,), name="median_forecast",
    )(model(input_sequence))
    wrapper = tf.keras.Model(input_sequence, median)
    explain = shap.GradientExplainer(wrapper, background, batch_size=128)
    print(f"Explaining {len(test)} archived test sequences, 200 draws each.", flush=True)
    raw = np.asarray(explain.shap_values(test, nsamples=200, rseed=42))
    assert raw.shape in (test.shape, (*test.shape, 1)) and np.isfinite(raw).all()
    contributions = raw.reshape(test.shape).sum(axis=1) / scaler.scale_[0]
    np.testing.assert_allclose(contributions[:, 10:13], 0, rtol=0, atol=1e-8)
    order = np.argsort(np.abs(contributions).mean(axis=0))[::-1]
    old = json.loads((audit / "shap.json").read_text())["global_top10"]
    names = np.asarray(NAMES)
    assert names[order[:10]].tolist() == old
    np.savez_compressed(out, contribution=contributions, feature_value=test.sum(axis=1),
                        feature_name=names, order=order, train_index=train_idx, test_index=test_idx)
    print(f"Reproduced all ten previously reported ranks: {old}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    dest = p.parse_args().out
    dest.parent.mkdir(parents=True, exist_ok=True)
    global_attributions(dest)
