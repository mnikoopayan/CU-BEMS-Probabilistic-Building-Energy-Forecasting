# CU-BEMS Probabilistic Building Energy Forecasting

Reproducibility materials for **Probabilistic Operational Intelligence for Building Energy Management: Multi-Horizon Forecasting, Candidate Anomaly Screening, and Few-Shot Transfer Learning**.

**Start with [the revised workflow](pipeline/README.md).** This workflow uses completed-hour building measurements and calendar features; the three weather input slots are inactive. It compares models on matched forecast origins and evaluates Floor 4 adaptation with separate labeled validation. "Few-shot" refers to the adaptation windows, not the total labeled target history.

| Result | Revised evidence |
| --- | --- |
| Floor 6 one-step benchmark (1,699 test hours, five seeds per neural model) | [Five-seed scores](outputs/revision/r12_audit/one_step_summary.csv) and [saved predictions](outputs/revision/r12_audit/one_step) |
| Matched 1, 3, 6, 12, and 24 h forecasts (1,676 origins) | [Four-model comparison](outputs/revision/r13_audit/matched_scores.csv) and [interval tail misses](outputs/revision/r22_audit/tail_misses.csv) |
| Floor 6 screening (154 flagged hours in 110 episodes) | [Volume and counts](outputs/revision/r14_audit/screening_review_volume.json), [local upper-bound attribution](outputs/revision/r23_audit/verified_case.json), and [global median SHAP](outputs/revision/r16_audit/global_median_shap.npz) |
| Floor 4 adaptation (40 pairs on 1,953 common test hours) | [Paired RMSE and confidence intervals](outputs/revision/r25_audit/floor4_budget_paired_rmse.csv), [coverage, width, and pinball loss](outputs/revision/r15_audit/floor4_interval_by_budget.csv), and [screening volume](outputs/revision/r21_audit/floor4_screening_by_budget.csv) |
| Figures and forecast-time audit | [Manuscript artwork](outputs/revision/figures), [input availability audit](outputs/revision/r12_audit/input_audit.json), and [transfer audit](outputs/revision/r24_audit/audit.json) |

On Floor 6, the one-step CNN-LSTM has mean RMSE of 4.041 kWh and empirical coverage of 90.81% for a nominal 90% interval. Floor 4 transfer improves mean RMSE and mean pinball loss at each budget but reduces interval coverage and increases screening flags. A flag is an interval exceedance, not a confirmed fault. Live deployment and operator outcomes were not evaluated.

## Data

The original [CU-BEMS dataset paper](https://doi.org/10.1038/s41597-020-00582-3) describes data collected at Chamchuri 5, Chulalongkorn University. The raw floor files are tracked with Git LFS. See [data/README.md](data/README.md) for provenance.

## Earlier analysis

The notebook in `notebooks/` and the files under `outputs/metrics/` and `outputs/figures/` are historical and do not support the revised manuscript's numbers. The [prior repository snapshot](https://github.com/mnikoopayan/CU-BEMS-Probabilistic-Building-Energy-Forecasting/tree/c8d28f3d7873f6c45811abe885daa45f6d1d03ad) also preserves the earlier training script and README. Use `outputs/revision/` for the current results.
