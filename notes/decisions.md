# Data and evaluation decisions

Every decision that changes the data or the evaluation. The **current setting** is what the
submitted run used (all live in `src/config.py`; change one and re-run from the notebook listed).
The **Reason** lines are yours to write, in your own words, using the evidence pointed to.

| # | Decision | Current setting | Alternatives | Evidence (notebook / cell) | Re-run from |
|---|---|---|---|---|---|
| 1 | Keep `Destination Port` as a feature? | `USE_DEST_PORT = False` (dropped) | `True` | 02: "keep vs drop Destination Port" table and the port-per-label table | 02 |
| 2 | Conflicting duplicates (same features, different labels) | `CONFLICT_POLICY = "drop_all"` | `"keep_one"` (majority label) | 01 `shot-A02`; 02 `shot-A04` (stage table) | 02 |
| 3 | Negative values in non-negative columns | `NEGATIVE_POLICY = "flag_and_clip"` | `"clip"` | 01 section 4 (most frequent negative values, e.g. `-1` in `Init_Win_bytes_*`); 02 step 3 table | 02 |
| 4 | Stratification of the split | `STRATIFY_BY = "label_orig"` | `"y"` | 02 `shot-A07` (every attack label present in every split) | 02 |
| 5 | Identical columns | keep the first column of each identical group, drop the others **before** deduplication | - | 01 section 5; 02 `shot-A04` (dropped columns) | 02 |
| 6 | Constant columns | removed by `VarianceThreshold(0)` **fitted on train** (not before the split) | drop before split | 02 `shot-A05` (`describe_fitted`) | 02 |
| 7 | NaN / Infinity | `+-Inf -> NaN`, then median imputation fitted on train | other imputers, missing-indicator | 01 section 4 (all NaN/Inf rows have `Flow Duration == 0`) | 02 |
| 8 | Scaling | `log1p` then `StandardScaler` fitted on train | scaler only | 02 `shot-A05` and scaler-mean check | 02 |
| 9 | Reading as float32 | as required by the assignment | float64 | 01 float32 vs float64 duplicate check | 01 |
| 10 | Baseline tuning | stratified 300,000-row subsample of train, validation PR-AUC; final fit on full train | full train for tuning | 03 `shot-A08`, `shot-A09` | 03 |
| 11 | MLP configuration | 2 hidden layers (128, 64), ReLU, dropout 0.2, Adam lr 1e-3, weight decay 1e-5, batch 2048, max 40 epochs, patience 5 | other sizes | 04 `shot-A10`-`shot-A13` | 04 |
| 12 | Class imbalance in the MLP | `BCEWithLogitsLoss(pos_weight = n_neg / n_pos)` from train | weighted sampler, `sqrt`, none | 04 pos_weight cell | 04 |
| 13 | Threshold rule (fixed before opening test) | `THRESHOLD_RULE = "max_f1"` on validation | `"recall_at_fpr"` with `MAX_FPR = 0.01` | 05 section 1 | 05 |
| 14 | "Best model" rule | highest **validation** PR-AUC (MLP = mean of its seeds) | - | 05 section 3 | 05 |
| 15 | Naive pipeline columns | same feature columns as the clean pipeline (only the 3 leakage routes differ) | naive keeps all columns | 06 `shot-A18` | 06 |
| 16 | Data source | 8 CSVs from a Hugging Face mirror (see README); per-file MD5 in `reports/results/raw_file_md5.csv` | official `MachineLearningCSV.zip` + `.md5` | README "Data" | 01 |

## Reasons (YOU WRITE)

1. Destination Port:
2. Conflicting duplicates:
3. Negative values:
4. Stratification:
5. Identical columns:
6. Constant columns:
7. NaN / Infinity:
8. Scaling:
9. float32:
10. Baseline tuning:
11. MLP configuration:
12. pos_weight:
13. Threshold rule:
14. Best-model rule:
15. Naive pipeline columns:
16. Data source:
