# Answers to the task questions (YOU WRITE, in your own words)

The assignment requires that you answer these yourself. Every number you use must come from a
notebook output (also stored in `reports/results/summary.json`).

## Task 1: Data audit
**Q1.1 Which problem found in the audit is the most dangerous for model evaluation, and why?**
Evidence: 01 `shot-A02`, `shot-A03`.

**Q1.2 Why does the dataset contain a day with benign traffic only, and why is that day useful?**
Evidence: 01 `shot-A01` (row `Mon`).

## Task 2: Cleaning and leakage-free splits
**Q2.1 Why must duplicates be removed before splitting and not after?**
Evidence: 02 `shot-A04`; 06 `shot-A19`.

**Q2.2 Why must column removal come before deduplication? What happens if you drop Destination Port after deduplicating?**
Evidence: 02 "keep vs drop Destination Port" table (compare `exact_duplicates`), and the PortScan row of the per-label before/after table.

**Q2.3 Which of your preprocessing steps learn from the data, and which do not? Why does the difference matter?**
Evidence: 02 `shot-A05` (`learns from train` column) and the scaler-mean check.

## Task 3: Classical baselines
**Q3.1 What does each baseline tell you that the MLP results alone cannot?**
Evidence: 03 final table; 05 `shot-A15`.

**Q3.2 Why do tree-based models often perform well on tabular flow features?**
Evidence: 03 `shot-A09`; 05 per-label detections of all models.

## Task 4: MLP
**Q4.1 What does pos_weight change in the loss, and how did you choose its value?**
Evidence: 04 pos_weight cell (`compute_pos_weight` source + class counts).

**Q4.2 Why is early stopping done on the validation set and never on the test set?**
Evidence: 04 `shot-A11`.

**Q4.3 How large is the variation between seeds, and what does it mean for comparing models?**
Evidence: 04 `shot-A13` (std) vs. the gaps between models in 05 `shot-A15`.

## Task 5: Evaluation
**Q5.1 Why is PR-AUC the primary metric here and not accuracy?**
Evidence: 05 `shot-A15` (accuracy vs PR-AUC / recall / FPR), class balance of the test split.

**Q5.2 Your FPR on the test set means how many false alarms per day for a SOC that sees 1 million flows per day?**
Evidence: 05 "False alarms per day" table.

**Q5.3 Is the vendor's claim of 99.9% accuracy meaningful? Explain using your own results.**
Evidence: 05 `shot-A15` (accuracy), `shot-A17` (per-label recall); 06 `shot-A20`.

**Task 5 step 4 (error analysis): which attack families are missed, what do the missed flows have in common?**
Evidence: 05 section 4 (FN per label, sampled FN/FP flows, missed-vs-detected medians); `reports/results/misclassified_examples.csv`.

**Task 5 step 5: which model is best, and is it worth its computational cost?**
Evidence: 05 `shot-A15` (`train_s`, `infer_ms_per_10k`).

## Task 6: Leakage experiment
**Short paragraph: why do the naive numbers differ from the clean ones, and why must they not be reported as results?**
Evidence: 06 `shot-A19`, `shot-A20`, seen/unseen table.

**Q6.1 Which metric changed most between the naive and the clean pipeline, and why?**
Evidence: 06 `shot-A20` (`delta` column).

**Q6.2 How could a reviewer detect this kind of leakage in someone else's paper?**
Evidence: what you had to do in 02 to prove independence (`shot-A06`, manifest).
