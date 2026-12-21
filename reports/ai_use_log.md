# AI use log (supporting evidence for Appendix B)

Tool: Claude Code (Anthropic), model Claude Opus 5.5 (`claude-opus-5-5`).

| Date | Task | What the AI generated | What I verified myself |
|---|---|---|---|
| 2026-12-21 | Setup | Project layout, `requirements.txt`, `Makefile`, `.gitignore`, `scripts/verify_md5.sh`, `scripts/download_data_mirror.sh`; downloaded the eight CSVs from a Hugging Face mirror (the official page needs a registration form) and checked them against the mirror's SHA-256 values | |
| 2026-12-21 | Task 1 | `src/data_io.py`, `src/audit.py`, `notebooks/01_audit.ipynb` (counting cells, tables, figures; the conclusion column is left empty) | |
| 2026-12-21 | Task 2 | `src/cleaning.py`, `src/splits.py`, `src/preprocess.py`, `notebooks/02_cleaning_splits.ipynb`, split manifest + rebuild check, `tests/test_pipeline.py` | |
| 2026-12-21 | Task 3 | `src/models_baseline.py`, `notebooks/03_baselines.ipynb` | |
| 2026-12-21 | Task 4 | `src/mlp.py` (model class, training loop, early stopping), `notebooks/04_mlp.ipynb` | |
| 2026-12-21 | Task 5 | `src/metrics.py` (threshold rules, metrics, `TestSetGuard`), `notebooks/05_evaluation.ipynb` | |
| 2026-12-21 | Task 6 | `src/leakage.py`, `notebooks/06_leakage_experiment.ipynb` | |
| 2026-12-21 | Report | `reports/report.tex` skeleton (structure, figure/table wiring, references, TODO markers only), `scripts/make_screenshots.py`, `notes/decisions.md` (table of settings, reasons left empty), `notes/answers_template.md` (questions + where to look, no answers) | |
| 2026-12-21 | Runs | Executed all notebooks end to end (a 5% sample smoke test first, then the full data once) | |
| 2026-12-21 | Task 1 | Wrote the one-line audit conclusions (`CONCLUSIONS` in notebook 01) and re-ran notebook 01 | |
| 2026-12-21 | Report | Drafted the full report text (IEEE layout, Word): all sections, tables, figure captions, answers to the task questions, references, Appendix A captions and the Appendix B disclosure text (names, contributions and "what we verified" left for the team) | |
| 2026-12-21 | Report | Team rewrote the introduction and the answers to the task questions in their own words; Claude inserted the rewritten text and the authors' names into the report | |
