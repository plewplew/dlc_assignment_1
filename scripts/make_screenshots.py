"""Screenshots for Appendix A, taken from the EXECUTED notebooks.

Every notebook cell tagged `shot-AXX` is rendered by nbconvert (JupyterLab template, which shows
the execution counter "[n]:") and captured with code + output in one PNG:
    reports/screenshots/AXX_<short-name>.png
plus reports/screenshots/index.md with the suggested captions.

Needs the dev extra:  .venv/bin/pip install playwright   (uses an installed Chrome/Chromium)
Run after `make all`:  make screenshots
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
OUT = ROOT / "reports" / "screenshots"
HTML = OUT / "_html"

SHOTS = {
    "A01": ("01_audit", "task1_label_distribution", "Task 1: label distribution per capture session (table and figure)"),
    "A02": ("01_audit", "task1_duplicates_conflicts", "Task 1: counting exact duplicates and conflicting duplicates"),
    "A03": ("01_audit", "task1_audit_table", "Task 1: final audit table"),
    "A04": ("02_cleaning_splits", "task2_rows_before_after_dedup", "Task 2: columns dropped, then rows before and after deduplication"),
    "A05": ("02_cleaning_splits", "task2_pipeline_fit_train", "Task 2: preprocessing pipeline fitted on train, applied to validation and test"),
    "A06": ("02_cleaning_splits", "task2_overlap_check", "Task 2: overlap check between splits (0 / 0 / 0)"),
    "A07": ("02_cleaning_splits", "task2_split_sizes", "Task 2: split sizes and label counts per split"),
    "A08": ("03_baselines", "task3_logreg_search", "Task 3: logistic regression search and validation PR-AUC of every value tried"),
    "A09": ("03_baselines", "task3_hgb_search", "Task 3: gradient boosting search and validation PR-AUC of every value tried"),
    "A10": ("04_mlp", "task4_model_class", "Task 4: MLP model class and parameter count"),
    "A11": ("04_mlp", "task4_training_loop", "Task 4: training loop with early stopping on validation PR-AUC"),
    "A12": ("04_mlp", "task4_learning_curves", "Task 4: learning curves (loss and validation PR-AUC per epoch)"),
    "A13": ("04_mlp", "task4_seeds", "Task 4: results of the three seeds with mean and standard deviation"),
    "A14": ("04_mlp", "task4_cost", "Task 4: parameter count, training time and inference time"),
    "A15": ("05_evaluation", "task5_test_metrics", "Task 5: test-set evaluation and metric table for all models"),
    "A16": ("05_evaluation", "task5_confusion_matrix", "Task 5: confusion matrix of the best model"),
    "A17": ("05_evaluation", "task5_per_label_recall", "Task 5: recall per attack label with counts"),
    "A18": ("06_leakage_experiment", "task6_naive_pipeline", "Task 6: naive pipeline code"),
    "A19": ("06_leakage_experiment", "task6_copies_in_train", "Task 6: naive test rows with an exact copy in naive train"),
    "A20": ("06_leakage_experiment", "task6_naive_vs_clean", "Task 6: naive vs clean metrics side by side"),
}

CSS = """
.jp-Notebook { padding: 8px !important; }
body { background: white !important; }
"""


def browser_path() -> str | None:
    for cand in ("google-chrome", "chromium", "chromium-browser"):
        p = shutil.which(cand)
        if p:
            return p
    return None


def main() -> None:
    from playwright.sync_api import sync_playwright

    HTML.mkdir(parents=True, exist_ok=True)
    notebooks = sorted({nb for nb, _, _ in SHOTS.values()})
    for nb in notebooks:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html",
                        "--output-dir", str(HTML), str(NB_DIR / f"{nb}.ipynb")],
                       check=True, capture_output=True)

    lines = ["# Appendix A screenshots", "", "| File | Suggested caption |", "|---|---|"]
    with sync_playwright() as p:
        exe = browser_path()
        browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1.5)
        current = None
        for shot, (nb, short, caption) in SHOTS.items():
            if nb != current:
                page.goto((HTML / f"{nb}.html").as_uri())
                page.add_style_tag(content=CSS)
                current = nb
            cell = page.locator(f".celltag_shot-{shot}")
            if cell.count() != 1:
                print(f"{shot}: cell not found in {nb} (count={cell.count()})")
                continue
            target = OUT / f"{shot}_{short}.png"
            cell.screenshot(path=str(target))
            lines.append(f"| `{target.name}` | Fig. {shot}. {caption} |")
            print(f"{shot}: {target.relative_to(ROOT)}")
        browser.close()
    (OUT / "index.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
