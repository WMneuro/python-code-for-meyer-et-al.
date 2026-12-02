"""Score eyeblink conditioning trials and sessions.

This ports the CS1-US branch of EBCC_CSV.m. For each included trial
(not a bad trial and within the trial limit; see ``preprocessing``):

- startle:  any bin in the startle window >= CR threshold
- early CR: any bin in the early window >= CR threshold (this window is
  empty with the current protocol, as in the script)
- CR:       first bin in the CR window >= CR threshold. Then
    onset  = that bin's time - CS onset (ms)
    peak   = latency of the window's maximum, as (t-1)*binwidth + (early_end - CS onset)
    amp    = the window's maximum (raw signal, not baseline-subtracted)
- UR amp:   maximum in the UR window (100 ms after US offset)

The CR threshold is baseline mean + ``cr_above_baseline`` (computed in
preprocessing). Trial categories follow the script: 1 = CR, -1 = rejected
(pre-CS blink), 0 = no CR.

Session summaries follow the script, with these changes:

- % pre-CS blinks is divided by the number of trials in the session (within
  the trial limit), not by the length of the script's trial list.
- Means, SDs and percentages that have nothing to average are NaN, where
  the script wrote 0.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from meyer_et_al.manifest import ProjectManifest
from meyer_et_al.preprocessing.cleaning import scoring_windows
from meyer_et_al.protocol import Protocol, load_protocol


def _first_crossing(values: np.ndarray, threshold: float) -> int | None:
    """Index of the first value >= threshold, or None."""
    hits = np.flatnonzero(values >= threshold)
    return int(hits[0]) if hits.size else None


def score_trials(
    data: np.ndarray, trials: pd.DataFrame, protocol: Protocol, bin_width_ms: float
) -> pd.DataFrame:
    """Score every trial; returns one row per trial (same order as ``data``).

    ``trials`` is the preprocessing trial table (needs ``cr_threshold``,
    ``pre_cs_blink`` and ``included``). Trials that are not included get
    NaN/False scores.
    """
    if len(trials) != len(data):
        raise ValueError("The trial table must have one row per trial in data.")

    windows = scoring_windows(protocol, bin_width_ms)
    timing = protocol.timing
    cr_first, cr_last = windows["cr"]
    peak_offset_ms = timing.early_end_ms - timing.cs_onset_ms

    def window(row: np.ndarray, name: str) -> np.ndarray:
        if name not in windows:
            return row[:0]
        first, last = windows[name]
        return row[first - 1 : last]  # 1-based inclusive -> Python slice

    n = len(data)
    out = {
        "startle": np.zeros(n, dtype=bool),
        "early_cr": np.zeros(n, dtype=bool),
        "cr": np.zeros(n, dtype=bool),
        "cr_onset_ms": np.full(n, np.nan),
        "cr_peak_ms": np.full(n, np.nan),
        "cr_amp": np.full(n, np.nan),
        "cr_mag": np.full(n, np.nan),
        "ur_amp": np.full(n, np.nan),
    }

    thresholds = trials["cr_threshold"].to_numpy()
    included = trials["included"].to_numpy(dtype=bool)
    for i in np.flatnonzero(included):
        row = data[i]
        threshold = thresholds[i]

        out["startle"][i] = _first_crossing(window(row, "startle"), threshold) is not None
        out["early_cr"][i] = _first_crossing(window(row, "early"), threshold) is not None

        cr_values = window(row, "cr")
        out["cr_mag"][i] = 0.0  # magnitude over all scored trials: 0 if no CR
        crossing = _first_crossing(cr_values, threshold)
        if crossing is not None:
            peak_index = int(np.argmax(cr_values))  # first maximum, like MATLAB max
            out["cr"][i] = True
            out["cr_onset_ms"][i] = (cr_first + crossing) * bin_width_ms - timing.cs_onset_ms
            out["cr_peak_ms"][i] = peak_index * bin_width_ms + peak_offset_ms
            out["cr_amp"][i] = cr_values[peak_index]
            out["cr_mag"][i] = cr_values[peak_index]

        out["ur_amp"][i] = window(row, "ur").max()

    scores = pd.DataFrame(out)
    category = np.where(scores["cr"], 1, np.where(trials["pre_cs_blink"].to_numpy(dtype=bool), -1, 0))
    keep = ["trial", "file_id", "part", "file_trial", "pre_cs_blink", "bad_trial",
            "over_trial_limit", "included", "cr_threshold"]
    result = pd.concat(
        [trials[[c for c in keep if c in trials.columns]].reset_index(drop=True), scores],
        axis=1,
    )
    result.insert(1, "category", category)
    return result


def _sd(values: np.ndarray) -> float:
    """Sample SD like MATLAB std (N-1); one value gives 0, none gives NaN."""
    if values.size == 0:
        return math.nan
    if values.size == 1:
        return 0.0
    return float(np.std(values, ddof=1))


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else math.nan


def onset_histogram(onsets_ms: np.ndarray, protocol: Protocol) -> np.ndarray:
    """Count CR onsets in equal bins from CS onset, like the script's CR1bins.

    Bin k (1-based) holds onsets in ((k-1)*size, k*size]; onsets <= 0 go in bin 1.
    """
    n_bins = protocol.scoring.onset_histogram_bins
    size = (protocol.scoring.onset_histogram_end_ms - protocol.timing.cs_onset_ms) / n_bins
    counts = np.zeros(n_bins, dtype=int)
    for onset in onsets_ms:
        k = max(1, math.ceil(onset / size))
        if k > n_bins:
            raise ValueError(
                f"CR onset {onset:.1f} ms is past the onset histogram's last bin; "
                "check scoring.onset_histogram_end_ms in the protocol."
            )
        counts[k - 1] += 1
    return counts


def summarize_session(scores: pd.DataFrame, protocol: Protocol) -> dict[str, float | int]:
    """Session-level measures from ``score_trials`` output (CS1-US columns of summary.tsv)."""
    in_session = ~scores["over_trial_limit"].to_numpy(dtype=bool) if "over_trial_limit" in scores else np.ones(len(scores), bool)
    scored = scores[scores["included"].to_numpy(dtype=bool)]
    crs = scored[scored["cr"]]
    n_session = int(in_session.sum())
    n_scored = len(scored)

    def pct(count: int, total: int) -> float:
        return 100.0 * count / total if total else math.nan

    summary: dict[str, float | int] = {
        "n_trials": n_session,
        "n_scored": n_scored,
        "n_cr": len(crs),
        "pct_cr": pct(len(crs), n_scored),
        "cr_mag": _mean(scored["cr_mag"].to_numpy()),
        "cr_amp": _mean(crs["cr_amp"].to_numpy()),
        "cr_onset_ms": _mean(crs["cr_onset_ms"].to_numpy()),
        "cr_onset_sd_ms": _sd(crs["cr_onset_ms"].to_numpy()),
        "cr_peak_ms": _mean(crs["cr_peak_ms"].to_numpy()),
        "cr_peak_sd_ms": _sd(crs["cr_peak_ms"].to_numpy()),
        "ur_amp": _mean(scored["ur_amp"].to_numpy()),
        "pct_early_cr": pct(int(scored["early_cr"].sum()), n_scored),
        "pct_startle": pct(int(scored["startle"].sum()), n_scored),
        "pct_pre_cs_blink": pct(int(scores["pre_cs_blink"].to_numpy(dtype=bool)[in_session].sum()), n_session),
    }
    for k, count in enumerate(onset_histogram(crs["cr_onset_ms"].to_numpy(), protocol), start=1):
        summary[f"cr_onset_bin_{k}"] = int(count)
    return summary


def load_preprocessed_arrays(npz_path: Path) -> tuple[np.ndarray, float, pd.DataFrame]:
    """Trial data, bin width and trial table saved by ``meyer preprocess``."""
    trials_path = npz_path.with_name(f"{npz_path.stem}_trials.csv")
    if not npz_path.is_file() or not trials_path.is_file():
        raise FileNotFoundError(
            f"Preprocessed files for {npz_path.stem} not found in {npz_path.parent}. "
            "Run `meyer preprocess` first."
        )
    with np.load(npz_path) as saved:
        data = saved["data"]
        bin_width_ms = float(saved["bin_width_ms"])
    trials = pd.read_csv(trials_path, dtype={"part": str}, keep_default_na=False)
    return data, bin_width_ms, trials


def score_manifest(
    manifest: ProjectManifest,
    preprocessed_dir: str | Path,
    output_dir: str | Path,
) -> pd.DataFrame:
    """Score every session in the manifest from its preprocessed files.

    Writes ``<session_id>_trial_scores.csv`` per session and
    ``session_scores.csv`` (one row per session) to ``output_dir``.
    """
    preprocessed_dir = Path(preprocessed_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for experiment in manifest.experiments:
        protocol = load_protocol(manifest.protocol_path(experiment))
        for animal in experiment.animals:
            for session in animal.sessions:
                data, bin_width_ms, trials = load_preprocessed_arrays(
                    preprocessed_dir / f"{session.session_id}.npz"
                )
                scores = score_trials(data, trials, protocol, bin_width_ms)
                scores.to_csv(output_dir / f"{session.session_id}_trial_scores.csv", index=False)
                rows.append(
                    {
                        "experiment_id": experiment.experiment_id,
                        "animal_id": animal.animal_id,
                        "group": animal.group or "",
                        "session_id": session.session_id,
                        "session_number": session.session_number,
                        **summarize_session(scores, protocol),
                    }
                )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "session_scores.csv", index=False)
    return summary
