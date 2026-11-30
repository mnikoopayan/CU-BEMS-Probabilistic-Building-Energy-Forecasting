# Revised analysis workflow

Run the commands below from the repository root in Python 3.10. The main README links the verified artifacts. The `r*_audit` directory names identify the revision analyses that produced the saved files. No code or artifact outside the repository is required for the saved-score checks after downloading Floors 4 and 6.

## Verify the reported results without retraining

```sh
git lfs install
git lfs pull --include="data/raw/Floor4.csv,data/raw/Floor6.csv"
python -m venv .venv
source .venv/bin/activate
python -m pip install -r pipeline/verify-requirements.txt
python pipeline/verify_revision.py
```

This check recomputes the one-step, matched multi-horizon, and paired Floor 4 scores, the primary screening statistics, and the forecast-time input audit. It checks the checkpoint digest and the 21 figure digests. It does not retrain models or recompute SHAP.

The input audit uses raw public power readings and the saved weather donor-timestamp snapshot. The snapshot retains timestamp availability, not Meteostat values. All three archived weather series were present at each joined hour. Converting the old UTC timestamps to Bangkok time exposes the original alignment problem; no archived weather measurements enter the revised models. Power uses prior-only fills; the split-internal lookback and test origins are unchanged.

## Train models and score new runs

```sh
python -m pip install -r pipeline/requirements.txt
python pipeline/rerun_r12_forecasts.py runs/forecast --cpu
python pipeline/rerun_r12_forecasts.py runs/forecast --architectures CNN-LSTM LSTM --seeds 42 --multi --cpu
python pipeline/rerun_r12_transfer.py runs/forecast
python pipeline/summarize_r12.py runs/forecast
python pipeline/score_r13_comparison.py runs/matched --previous runs/forecast --lstm-runs runs/forecast
python pipeline/plot_r12_forecasts.py runs/forecast
```

The source training script uses fixed configurations, not a new hyperparameter search. The published Floor 4 experiment reuses the validation-selected recipe from the earlier search, the same 40 adaptation windows, and the saved, weather-disabled Floor 6 seed-42 checkpoint. The transfer command loads that published checkpoint by design; new source training does not silently overwrite it. For a quick transfer run, append `--window 1 1`. The exact reported statistics are computed from archived predictions. Retraining on another hardware/software stack may not be bitwise identical. Apple Silicon users can optionally install `tensorflow-metal==1.1.0` for the matching historical accelerator. The reported inference timing is hardware dependent.

For a **new** recipe search, use the separate validated commands below. The selection command neither constructs nor scores test sequences; the evaluation command requires a recipe locked to the source digest. This is not required to reproduce the fixed-recipe results above.

Run `python pipeline/check_transfer_protocol.py` to check the feature order, split boundaries, window starts, and validation-only routing without retraining.

```sh
SOURCE=outputs/revision/r12_audit/one_step/CNN-LSTM/42/model.keras
MANIFEST=outputs/revision/r24_audit/floor6_seed42_source.json
python scripts/run_few_shot_protocol_search.py select --source-checkpoint "$SOURCE" --source-manifest "$MANIFEST" --output-dir runs/selection
python scripts/run_few_shot_protocol_search.py evaluate --source-checkpoint "$SOURCE" --source-manifest "$MANIFEST" --recipe runs/selection/locked_recipe.json --output-dir runs/evaluation
```

## Audit, interpretation, and figures

```sh
python pipeline/audit_r12_input_availability.py runs/input-audit
python pipeline/audit_r22_intervals.py outputs/revision/r12_audit/multi/CNN-LSTM/42/predictions.npz outputs/revision/r13_audit/matched_scores.csv runs/tail_misses.csv
python pipeline/score_r15_floor4_intervals.py outputs/revision/r12_audit outputs/revision/r24_audit/audit.json runs/floor4-intervals
python pipeline/audit_r16_shap.py runs/global_median_shap.npz
python pipeline/score_r23_case.py runs/local-case
python pipeline/plot_r16_figures.py runs/figures
```

The SHAP commands use the published checkpoint, the saved predictions and the recorded background and sample seeds. They explain the model's median globally and its violated upper prediction bound locally, not the physical cause of the load. The figure script reads the saved estimates so the published layout can be regenerated without rerunning SHAP; Times New Roman was used for its layout checks. `outputs/revision/figures/` contains the exact artwork embedded in the revised manuscript, including diagrams and other figures prepared separately.
