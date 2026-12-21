"""Seeding and environment report, called at the top of every notebook."""
from __future__ import annotations

import os
import platform
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Fix the seeds of Python, NumPy and PyTorch.

    scikit-learn has no global seed: every estimator and split in this project
    receives ``random_state=SEED`` explicitly (see src/config.py).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # torch is only needed from Task 4 on
        pass


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return float("nan")


def env_report() -> dict:
    """Print library versions and hardware; return them as a dict."""
    import matplotlib
    import pandas as pd
    import sklearn

    info = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    info.update(
        {
            "os": f"{platform.system()} {platform.release()}",
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(),
            "ram_gb": round(_ram_gb(), 1),
        }
    )
    width = max(len(k) for k in info)
    for k, v in info.items():
        print(f"{k:<{width}} : {v}")
    return info
