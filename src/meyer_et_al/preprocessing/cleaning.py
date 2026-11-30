"""Trial screening, following EBCC_CSV.m.

For each trial the script looks at the pre-CS baseline window
(Trial1Start to just before CS1onset) and computes:

- the CR threshold: baseline mean + AbsThresh
- a pre-CS blink flag: baseline max >= Spontcriterion
- a bad-trial flag: baseline max >= Badcriterion (these trials are excluded)

Trials numbered above the protocol's ``max_trials`` are also excluded.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from meyer_et_al.protocol import Protocol


def ms_to_bin(ms: float, bin_width_ms: float) -> int:
    """Convert a time in ms to a bin number exactly like MATLAB's round(ms/binwidth).

    The result is a 1-based bin number, as in MATLAB. Subtract 1 for a
    Python index. (MATLAB rounds halves away from zero; Python's round()
    does not, so this uses floor(x + 0.5).)
    """
    return int(math.floor(ms / bin_width_ms + 0.5))


def baseline_window(protocol: Protocol, bin_width_ms: float) -> slice:
    """Python slice for MATLAB's ``Trial1Start_bin:(CS1onset_bin-1)``."""
    start_bin = ms_to_bin(protocol.timing.baseline_start_ms, bin_width_ms)
    cs_bin = ms_to_bin(protocol.timing.cs_onset_ms, bin_width_ms)
    # MATLAB bins start..cs-1 (1-based, inclusive) -> Python start-1 .. cs-2.
    return slice(start_bin - 1, cs_bin - 1)


def scoring_windows(protocol: Protocol, bin_width_ms: float) -> dict[str, tuple[int, int]]:
    """Analysis windows of EBCC_CSV.m as (first_bin, last_bin), 1-based and inclusive.

    - baseline: Trial1Start_bin .. CS1onset_bin-1
    - startle:  CS1onset_bin .. CS1alpha_bin
    - early:    CS1alpha_bin+1 .. CS1early_bin (left out when empty)
    - cr:       CS1early_bin+1 .. US1onset_bin-1
    - ur:       US1offset_bin .. US1offset_bin + round(100/binwidth)
    """
    timing = protocol.timing
    b = lambda ms: ms_to_bin(ms, bin_width_ms)  # noqa: E731
    windows = {
        "baseline": (b(timing.baseline_start_ms), b(timing.cs_onset_ms) - 1),
        "startle": (b(timing.cs_onset_ms), b(timing.startle_end_ms)),
        "early": (b(timing.startle_end_ms) + 1, b(timing.early_end_ms)),
        "cr": (b(timing.early_end_ms) + 1, b(timing.us_onset_ms) - 1),
        "ur": (b(timing.us_offset_ms), b(timing.us_offset_ms) + b(100)),
    }
    return {name: (first, last) for name, (first, last) in windows.items() if first <= last}


def screen_trials(data: np.ndarray, protocol: Protocol, bin_width_ms: float) -> pd.DataFrame:
    """Baseline statistics and screening flags for each trial (row) of ``data``.

    Rows are taken to be trials 1..N of the session, in order.
    """
    window = data[:, baseline_window(protocol, bin_width_ms)]
    baseline_mean = window.mean(axis=1)
    baseline_max = window.max(axis=1)
    thresholds = protocol.thresholds

    bad = baseline_max >= thresholds.bad_trial
    trial = np.arange(1, len(data) + 1)
    over_limit = (
        trial > protocol.max_trials if protocol.max_trials is not None
        else np.zeros(len(data), dtype=bool)
    )
    return pd.DataFrame(
        {
            "baseline_mean": baseline_mean,
            "baseline_max": baseline_max,
            "cr_threshold": baseline_mean + thresholds.cr_above_baseline,
            "pre_cs_blink": baseline_max >= thresholds.pre_cs_blink,
            "bad_trial": bad,
            "over_trial_limit": over_limit,
            "included": ~bad & ~over_limit,
        }
    )
