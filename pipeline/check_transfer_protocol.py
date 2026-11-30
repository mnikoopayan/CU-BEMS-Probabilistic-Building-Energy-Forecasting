from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

from paths import ROOT, SAVED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-pair", action="store_true")
    args = parser.parse_args()
    work = SAVED
    audit = json.loads((work / "r24_audit/audit.json").read_text())
    spec = importlib.util.spec_from_file_location("r24_runner", ROOT / "scripts/run_few_shot_protocol_search.py")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    runner.enable_mps_acceleration()
    path = work / "r12_audit/one_step/CNN-LSTM/42/model.keras"
    manifest = work / "r24_audit/floor6_seed42_source.json"
    source, params, fingerprint = runner.load_source_champion(path, manifest)
    assert audit["revised_source"]["checkpoint_sha256"] == fingerprint

    with patch.object(runner.json, "loads", return_value={
        **audit["revised_source"], "feature_order": audit["submitted_floor4_feature_order"],
    }):
        try:
            runner.load_source_champion(path, manifest)
        except ValueError as error:
            assert "feature order" in str(error)
        else:
            raise AssertionError("Legacy feature order was not rejected")

    pool, val, test = runner.load_floor4(include_test=True)
    assert [len(pool), len(val), len(test)] == [9223, 1976, 1977]
    select_pool, select_val = runner.load_floor4(include_test=False)
    pd.testing.assert_frame_equal(select_pool, pool)
    pd.testing.assert_frame_equal(select_val, val)
    for days, starts in audit["floor4_starts"].items():
        assert runner.sample_non_overlapping_window_starts(
            len(pool)-24, int(days)*24, 10, runner.BASE_SEED+int(days),
        ) == starts
    stages = {}
    scores = []
    recipe = runner.PreprocessSpec("family_standard", "standard", family_aware=True)
    kwargs = dict(source_model=source, champion_params=params, train_pool_df_f4=pool, val_df_f4=val)

    def score(_, x, y, scaler):
        assert len(x) == len(y) == 1952, "Test data reached a selection scorer"
        scores.append(len(y))
        return 10.0

    # One six-window candidate fully exercises preprocessing, inference routing and score storage.
    with patch.object(runner, "train_scratch_model", return_value=object()), patch.object(
        runner, "train_transfer_model", return_value=object(),
    ), patch.object(runner, "compute_rmse", side_effect=score):
        window_args = dict(
            protocol_name="strict_primary", preprocess_spec=recipe,
            fine_tune_strategy="last_two_blocks", optim_spec=runner.OptimizationSpec(
                "small_batch_longer_patience", 5e-4, 32, 12, None,
            ), loss_spec=runner.LossSpec("weighted_median_quantile", "weighted"),
            budgets=[3, 14], windows_per_budget=3,
        )
        metrics, summary = runner.evaluate_recipe(eval_split="val", **kwargs, **window_args)
        assert len(scores) == 12 and len(metrics) == 6
        assert not any("Test RMSE" in c for c in metrics.columns)
        assert summary["Evaluation Split"].eq("val").all()
        for test_args in (dict(eval_split="val", test_df_f4=test), dict(eval_split="test")):
            try:
                runner.evaluate_recipe(**test_args, **kwargs, **window_args)
            except ValueError as error:
                assert "test block" in str(error)
            else:
                raise AssertionError("Invalid test-block usage was not rejected")

    def candidate_stub(**arguments):
        assert arguments["eval_split"] == "val" and "test_df_f4" not in arguments
        row = metrics.iloc[0]
        results = summary.copy()
        for field, value in {
            "Protocol": arguments["protocol_name"],
            "Preprocess": arguments["preprocess_spec"].name,
            "Fine-Tune Strategy": arguments["fine_tune_strategy"],
            "Optimization": arguments["optim_spec"].name,
            "Loss Strategy": arguments["loss_spec"].name,
        }.items():
            results[field] = value
        return row, results

    with patch.object(runner, "evaluate_recipe", side_effect=candidate_stub) as calls:
        runner.select_recipe(source, params, pool, val, lambda df, name: stages.update({name: df}))
        assert calls.call_count == 15
    assert len(stages["strict_protocol_stage_winners.csv"]) == 4

    window = pool.iloc[776:776+48]
    x, y, xv, yv, xt, yt, scaler = runner.prepare_window_splits(recipe, window, val, test)
    assert [len(y), len(yv), len(yt)] == [24, 1952, 1953]
    assert x.shape[1:] == (24, 20) and np.count_nonzero(xt[:, :, 10:13]) == 0
    paired = np.load(work / "r12_audit/floor4_sensitivity/1d_01.npz")
    np.testing.assert_allclose(scaler.inverse_transform(yt[:, None]).ravel(), paired["actual"], atol=1e-10)
    if args.real_pair:
        window_args.update(budgets=[1], windows_per_budget=1)
        metrics, _ = runner.evaluate_recipe(eval_split="test", test_df_f4=test, **kwargs, **window_args)
        old = [np.sqrt(np.mean((paired[mode][:, 1] - paired["actual"]) ** 2)) for mode in ("scratch", "transfer")]
        new = metrics.loc[0, ["Scratch Test RMSE (kWh)", "Transfer Test RMSE (kWh)"]].astype(float).to_numpy()
        np.testing.assert_allclose(new, old, rtol=1e-4, atol=1e-4)
        print(f"Real test pair reproduced: scratch {new[0]:.6f}, transfer {new[1]:.6f} kWh")
    print("Source contract, splits, archived windows, candidate ranking paths and test scoring guard passed")


if __name__ == "__main__":
    main()
