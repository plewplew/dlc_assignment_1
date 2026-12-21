"""Small notebook helpers: common setup and showing source code as cell output."""
from __future__ import annotations

import inspect

import pandas as pd

from . import config as C
from .seed import env_report, set_seed


def setup(title: str) -> dict:
    """Seed everything, set display options, print versions, hardware and decisions."""
    set_seed(C.SEED)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 140)
    pd.set_option("display.max_rows", 120)
    print(f"=== {title} ===")
    info = env_report()
    print("\nseeds: SEED =", C.SEED, "| MLP_SEEDS =", C.MLP_SEEDS,
          "| sklearn: random_state=SEED passed explicitly")
    print("decisions:", C.decisions())
    if C.SAMPLE_FRAC < 1.0:
        print(f"\n*** REDUCED DATA: SAMPLE_FRAC = {C.SAMPLE_FRAC} (state this in the report) ***")
    return info


def show_source(obj) -> None:
    """Display the source code of a class or function (for screenshots/defence)."""
    from IPython.display import Code, display

    display(Code(inspect.getsource(obj), language="python"))


def banner(text: str) -> None:
    line = "#" * (len(text) + 8)
    print(f"{line}\n### {text} ###\n{line}")
