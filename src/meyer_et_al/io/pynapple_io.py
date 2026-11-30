"""Represent sessions as Pynapple objects.

One session becomes one ``TsdFrame``:

- rows: time within the trial, in seconds (bin k is at k * bin width,
  as in EBCC_CSV.m)
- columns: trial numbers 1..N
- metadata: one entry per trial from the trial table (part, file_trial,
  baseline_mean, included, ...), so trials can be selected with e.g.
  ``emg[:, emg.included]``

Trial-relative epochs (baseline, startle, cr, ur) and events (CS onset,
US onset and offset) are shared by every trial, so they are given in the
same within-trial time and can be used with ``emg.restrict(...)``.

Note: the data files only hold each trial's 2 s window, so there is no
real time between trials here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pynapple as nap

from meyer_et_al.preprocessing.cleaning import scoring_windows
from meyer_et_al.preprocessing.preprocess import PreprocessedSession
from meyer_et_al.protocol import Protocol

# Columns of the trial table that become TsdFrame metadata. Session-wide
# values (animal_id, session_id, ...) are kept on NapSession instead.
_SESSION_COLUMNS = ["experiment_id", "animal_id", "session_id", "session_number", "trial"]


@dataclass(frozen=True)
class NapSession:
    """One session as Pynapple objects."""

    animal_id: str
    session_id: str
    session_number: int
    emg: nap.TsdFrame  # time within trial x trials, with per-trial metadata
    epochs: nap.IntervalSet  # analysis windows, with a "label" column
    events: dict[str, nap.Ts]  # cs_onset, us_onset, us_offset

    def epoch(self, label: str) -> nap.IntervalSet:
        """One analysis window, e.g. ``session.epoch("baseline")``."""
        return self.epochs[self.epochs.label == label]


def build_emg_frame(
    data: np.ndarray, bin_width_ms: float, trials: pd.DataFrame
) -> nap.TsdFrame:
    """TsdFrame with time as rows and trials as columns."""
    if len(trials) != data.shape[0]:
        raise ValueError("The trial table must have one row per trial in data.")
    time_s = np.arange(1, data.shape[1] + 1) * bin_width_ms / 1000.0
    metadata = trials.drop(columns=[c for c in _SESSION_COLUMNS if c in trials.columns])
    return nap.TsdFrame(
        t=time_s,
        d=data.T,
        columns=trials["trial"].to_numpy(),
        metadata=metadata.reset_index(drop=True).set_index(trials["trial"].to_numpy()),
    )


def build_epochs(protocol: Protocol, bin_width_ms: float) -> nap.IntervalSet:
    """Analysis windows as an IntervalSet, matching EBCC_CSV.m's bin ranges.

    Each window runs from a quarter bin before its first bin to a quarter
    bin after its last bin, so ``restrict`` keeps exactly the bins MATLAB
    used. (Edges exactly on a bin time can lose that bin to rounding, and
    half-bin padding would make neighbouring windows touch.)
    """
    windows = scoring_windows(protocol, bin_width_ms)
    to_s = bin_width_ms / 1000.0
    return nap.IntervalSet(
        start=[(first - 0.25) * to_s for first, _ in windows.values()],
        end=[(last + 0.25) * to_s for _, last in windows.values()],
        metadata={"label": list(windows)},
    )


def build_events(protocol: Protocol, trial_length_s: float) -> dict[str, nap.Ts]:
    """CS and US times (s from trial start), the same for every trial."""
    timing = protocol.timing
    trial = nap.IntervalSet(start=0.0, end=trial_length_s)
    times = {
        "cs_onset": timing.cs_onset_ms,
        "us_onset": timing.us_onset_ms,
        "us_offset": timing.us_offset_ms,
    }
    return {
        name: nap.Ts(t=np.array([ms / 1000.0]), time_support=trial)
        for name, ms in times.items()
    }


def _session_info(trials: pd.DataFrame) -> tuple[str, str, int]:
    first = trials.iloc[0]
    return str(first["animal_id"]), str(first["session_id"]), int(first["session_number"])


def to_pynapple(result: PreprocessedSession, protocol: Protocol) -> NapSession:
    """Convert a freshly preprocessed session."""
    return NapSession(
        animal_id=result.animal_id,
        session_id=result.session_id,
        session_number=result.session_number,
        emg=build_emg_frame(result.data, result.bin_width_ms, result.trials),
        epochs=build_epochs(protocol, result.bin_width_ms),
        events=build_events(protocol, result.data.shape[1] * result.bin_width_ms / 1000.0),
    )


def load_preprocessed(npz_path: str | Path, protocol: Protocol) -> NapSession:
    """Load a session saved by ``meyer preprocess`` as Pynapple objects.

    Reads ``<session_id>.npz`` and the ``<session_id>_trials.csv`` beside it.
    """
    npz_path = Path(npz_path)
    trials_path = npz_path.with_name(f"{npz_path.stem}_trials.csv")
    with np.load(npz_path) as saved:
        data = saved["data"]
        bin_width_ms = float(saved["bin_width_ms"])
    trials = pd.read_csv(trials_path, dtype={"part": str}, keep_default_na=False)

    animal_id, session_id, session_number = _session_info(trials)
    return NapSession(
        animal_id=animal_id,
        session_id=session_id,
        session_number=session_number,
        emg=build_emg_frame(data, bin_width_ms, trials),
        epochs=build_epochs(protocol, bin_width_ms),
        events=build_events(protocol, data.shape[1] * bin_width_ms / 1000.0),
    )
