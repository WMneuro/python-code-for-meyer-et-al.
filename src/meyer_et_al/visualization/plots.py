"""Peri-stimulus time histograms (PSTHs) of the EMG, grouped by session number.

For each session number (all Session 1s, all Session 2s, ...):

1. each animal's included trials are averaged into one trace,
2. the trace is averaged into time bins aligned to CS onset,
3. the mean and SEM are taken across animals (n = animals), so each animal
   counts once however many trials it has.

Time is in ms relative to CS onset. Bin edges fall on CS onset, so a bin
never straddles it.

Optional normalization, done per animal and session before averaging:

- baseline subtraction: subtract each trial's own pre-CS baseline mean
- z-score: (value - mean) / SD, where mean and SD come from the pre-CS
  baseline samples of all the session's included trials pooled together.
  Pooling keeps the SD stable; a single trial's baseline SD can be tiny.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from meyer_et_al.analysis.ebcc import load_preprocessed_arrays  # noqa: E402
from meyer_et_al.manifest import Experiment, ProjectManifest  # noqa: E402
from meyer_et_al.preprocessing.cleaning import baseline_window  # noqa: E402
from meyer_et_al.protocol import Protocol, load_protocol  # noqa: E402

# Plot style, matching the lab's plot_lifetime_simple.py.
LINE = "black"
CS_SHADE = "0.93"  # light gray fill over the CS window
STYLE = {
    "font.family": "sans-serif",
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def bin_trace(trace: np.ndarray, time_ms: np.ndarray, cs_onset_ms: float, bin_ms: float
              ) -> tuple[np.ndarray, np.ndarray]:
    """Average a trace into bins of ``bin_ms`` aligned to CS onset.

    Returns (bin centers in ms relative to CS onset, binned values). Each
    sample sits at its bin's time (k * bin width, as in EBCC_CSV.m). Partial
    bins at the trial edges are dropped.
    """
    relative = time_ms - cs_onset_ms
    index = np.floor(relative / bin_ms).astype(int)
    first = math.ceil((relative[0]) / bin_ms)  # first bin fully inside the trial
    last = math.floor(relative[-1] / bin_ms) - 1  # last bin fully inside the trial
    bins = np.arange(first, last + 1)
    values = np.array([trace[index == k].mean() for k in bins])
    return (bins + 0.5) * bin_ms, values


def animal_traces(
    manifest: ProjectManifest,
    experiment: Experiment,
    protocol: Protocol,
    preprocessed_dir: Path,
    bin_ms: float,
    baseline_subtract: bool,
    zscore: bool = False,
) -> pd.DataFrame:
    """One binned mean trace per animal and session (long format)."""
    if baseline_subtract and zscore:
        raise ValueError("Choose either baseline subtraction or z-scoring, not both.")
    rows = []
    for animal in experiment.animals:
        for session in animal.sessions:
            data, bin_width_ms, trials = load_preprocessed_arrays(
                preprocessed_dir / f"{session.session_id}.npz"
            )
            included = trials["included"].to_numpy(dtype=bool)
            if not included.any():
                continue
            trial_data = data[included]
            window = baseline_window(protocol, bin_width_ms)
            if baseline_subtract:
                trial_data = trial_data - trial_data[:, window].mean(axis=1, keepdims=True)
            elif zscore:
                baseline = trial_data[:, window]
                sd = baseline.std(ddof=1)
                if not sd > 0:
                    raise ValueError(
                        f"{session.session_id}: baseline SD is zero, cannot z-score."
                    )
                trial_data = (trial_data - baseline.mean()) / sd
            time_ms = np.arange(1, data.shape[1] + 1) * bin_width_ms
            centers, values = bin_trace(
                trial_data.mean(axis=0), time_ms, protocol.timing.cs_onset_ms, bin_ms
            )
            rows.append(pd.DataFrame({
                "animal_id": animal.animal_id,
                "session_number": session.session_number,
                "n_trials": int(included.sum()),
                "time_ms": centers,
                "emg": values,
            }))
    if not rows:
        raise ValueError(f"No included trials in experiment {experiment.experiment_id}.")
    return pd.concat(rows, ignore_index=True)


def psth_by_session(traces: pd.DataFrame) -> pd.DataFrame:
    """Mean and SEM across animals for each session number and time bin."""
    def summarize(group: pd.DataFrame) -> pd.Series:
        values = group["emg"].to_numpy()
        n = values.size
        sem = values.std(ddof=1) / math.sqrt(n) if n > 1 else math.nan
        return pd.Series({"mean": values.mean(), "sem": sem, "n_animals": n})

    return (
        traces.groupby(["session_number", "time_ms"])[["emg"]]
        .apply(summarize)
        .reset_index()
        .astype({"n_animals": int})
    )


def plot_sem_band(ax, time, mean, sem, color) -> int:
    """Shade mean ± SEM, leaving gaps where the SEM is missing (e.g. one animal)."""
    time, mean, sem = (np.asarray(x, dtype=float) for x in (time, mean, sem))
    valid = np.isfinite(mean) & np.isfinite(sem)
    if valid.any():
        ax.fill_between(time, mean - sem, mean + sem, where=valid,
                        color=color, alpha=0.20, linewidth=0, zorder=1)
    return int(valid.sum())


def plot_psth_by_session(
    psth: pd.DataFrame,
    protocol: Protocol,
    output: Path,
    *,
    title: str,
    y_label: str,
    ncols: int = 4,
    ymax: float | None = None,
) -> Path:
    """Small multiples: one panel per session number, shared axes.

    The CS window (CS onset to US onset) is shaded and US onset is a dashed
    line. Writes ``output`` as PNG and an SVG beside it.
    """
    sessions = sorted(psth["session_number"].unique())
    nrows = math.ceil(len(sessions) / ncols)
    timing = protocol.timing
    cs_start = 0.0
    cs_end = timing.us_onset_ms - timing.cs_onset_ms
    us_onset = timing.us_onset_ms - timing.cs_onset_ms

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(4.0 * ncols, 3.2 * nrows), sharex=True, sharey=True,
            squeeze=False,
        )
        for ax, number in zip(axes.flat, sessions):
            data = psth[psth["session_number"] == number]
            t, mean, sem = data["time_ms"], data["mean"], data["sem"]
            ax.axvspan(cs_start, cs_end, color=CS_SHADE, linewidth=0, zorder=0)
            plot_sem_band(ax, t, mean, sem, LINE)
            ax.plot(t, mean, color=LINE, linewidth=2, zorder=2)
            ax.axvline(us_onset, color="black", linestyle="--", linewidth=1, zorder=3)
            n = int(data["n_animals"].max())
            ax.set_title(f"Session {number} (n = {n})", loc="left")

        for ax in axes.flat[len(sessions):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("Time from CS onset (ms)")
        for ax in axes[:, 0]:
            ax.set_ylabel(y_label)
        if ymax is not None:
            axes.flat[0].set_ylim(top=ymax)

        # Name the shaded window and the dashed line once, on the first panel,
        # along the bottom edge where they stay clear of the response.
        first = axes.flat[0]
        label_at = first.get_xaxis_transform()  # x in data, y in axes fraction
        first.text((cs_start + cs_end) / 2, 0.03, "CS", fontsize=10, ha="center",
                   va="bottom", transform=label_at)
        first.text(us_onset, 0.03, " US", fontsize=10, ha="left", va="bottom",
                   transform=label_at)

        fig.suptitle(title, x=0.01, ha="left", fontsize=14)
        fig.tight_layout()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300)
        fig.savefig(output.with_suffix(".svg"))
        plt.close(fig)
    return output


def make_psth_figures(
    manifest: ProjectManifest,
    preprocessed_dir: str | Path,
    output_dir: str | Path,
    *,
    bin_ms: float = 10.0,
    baseline_subtract: bool = False,
    zscore: bool = False,
    ymax: float | None = None,
) -> list[Path]:
    """Write ``psth_<experiment>.png`` and ``psth_<experiment>.csv`` per experiment.

    The CSV holds the plotted values (session_number, time_ms, mean, sem,
    n_animals); ``psth_<experiment>_animals.csv`` holds each animal's trace.
    """
    if bin_ms <= 0:
        raise ValueError("bin_ms must be positive.")
    preprocessed_dir, output_dir = Path(preprocessed_dir), Path(output_dir)
    written = []
    for experiment in manifest.experiments:
        protocol = load_protocol(manifest.protocol_path(experiment))
        traces = animal_traces(
            manifest, experiment, protocol, preprocessed_dir, bin_ms, baseline_subtract,
            zscore,
        )
        psth = psth_by_session(traces)
        stem = f"psth_{experiment.experiment_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
        traces.to_csv(output_dir / f"{stem}_animals.csv", index=False)
        psth.to_csv(output_dir / f"{stem}.csv", index=False)
        if zscore:
            y_label = "z-score"
        elif baseline_subtract:
            y_label = "EMG − baseline"
        else:
            y_label = "EMG"
        written.append(plot_psth_by_session(
            psth, protocol, output_dir / f"{stem}.png",
            title=f"{experiment.name}: EMG PSTH by session ({bin_ms:g} ms bins)",
            y_label=y_label, ymax=ymax,
        ))
    return written
