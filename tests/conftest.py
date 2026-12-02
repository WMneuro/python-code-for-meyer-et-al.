import matplotlib

matplotlib.use("Agg")  # tests never open windows, even on a desktop

from pathlib import Path

import numpy as np
import pytest

N_BINS = 3968


def write_ebcc_csv(path: Path, data: np.ndarray, trial_numbers=None) -> Path:
    """Write a CSV in the same layout as the real data files."""
    if trial_numbers is None:
        trial_numbers = range(1, len(data) + 1)
    lines = [
        path.name,
        "Experiment & Condition:",
        "",
        "Trial Length: ,2.000000,sec.",
        f"Number of Bins: ,{data.shape[1]:.6f}",
        "Bin Width (msec): ,0.504000",
        "",
        "BEHAVIOR",
        "Trial",
    ]
    for number, row in zip(trial_numbers, data):
        lines.append(",".join([str(number)] + [f"{v:g}" for v in row]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


@pytest.fixture
def ebcc_csv():
    return write_ebcc_csv


@pytest.fixture
def n_bins():
    return N_BINS
