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

from meyer_et_al.visualization.style import (  # noqa: E402, F401
    CS_SHADE, GROUP_COLORS, LINE, STYLE,
)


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


def zscore_trials(data: np.ndarray, baseline: np.ndarray, label: str) -> np.ndarray:
    """Z-score ``data`` against the pooled mean and SD (ddof=1) of ``baseline``."""
    sd = baseline.std(ddof=1)
    if not sd > 0:
        raise ValueError(f"{label}: baseline SD is zero, cannot z-score.")
    return (data - baseline.mean()) / sd


def select_animals(experiment: Experiment, groups: list[str] | None = None,
                   *, need_groups: bool = False) -> list:
    """The experiment's animals, limited to ``groups`` when given.

    With ``need_groups`` (plotting by group) every selected animal must have
    a group in the manifest.
    """
    animals = list(experiment.animals)
    if groups:
        known = {a.group for a in animals if a.group}
        unknown = sorted(set(groups) - known)
        if unknown:
            raise ValueError(
                f"No animals in group(s) {', '.join(unknown)}; the manifest has "
                f"{', '.join(sorted(known)) or 'no groups'}."
            )
        animals = [a for a in animals if a.group in groups]
    if need_groups or groups:
        missing = [a.animal_id for a in animals if not a.group]
        if missing:
            raise ValueError(
                f"Animal(s) {', '.join(missing)} have no group. Rebuild the manifest "
                "with `meyer make-manifest ... --groups groups.csv --force`."
            )
    return animals


def group_colors(groups) -> dict[str, str]:
    """A fixed color per group name, so a group keeps its color in every panel."""
    names = sorted(set(groups))
    if len(names) > len(GROUP_COLORS):
        raise ValueError(
            f"{len(names)} groups is more than the {len(GROUP_COLORS)} colors available; "
            "use --group to plot fewer at a time."
        )
    return dict(zip(names, GROUP_COLORS))


def animal_traces(
    manifest: ProjectManifest,
    experiment: Experiment,
    protocol: Protocol,
    preprocessed_dir: Path,
    bin_ms: float,
    baseline_subtract: bool,
    zscore: bool = False,
    animals: list | None = None,
) -> pd.DataFrame:
    """One binned mean trace per animal and session (long format).

    ``animals`` limits it to those animals (default: all in the experiment).
    """
    if baseline_subtract and zscore:
        raise ValueError("Choose either baseline subtraction or z-scoring, not both.")
    rows = []
    for animal in experiment.animals if animals is None else animals:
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
                trial_data = zscore_trials(
                    trial_data, trial_data[:, window], session.session_id
                )
            time_ms = np.arange(1, data.shape[1] + 1) * bin_width_ms
            centers, values = bin_trace(
                trial_data.mean(axis=0), time_ms, protocol.timing.cs_onset_ms, bin_ms
            )
            rows.append(pd.DataFrame({
                "animal_id": animal.animal_id,
                "group": animal.group or "",
                "session_number": session.session_number,
                "n_trials": int(included.sum()),
                "time_ms": centers,
                "emg": values,
            }))
    if not rows:
        raise ValueError(f"No included trials in experiment {experiment.experiment_id}.")
    return pd.concat(rows, ignore_index=True)


def psth_by_session(traces: pd.DataFrame, by_group: bool = False) -> pd.DataFrame:
    """Mean and SEM across animals for each session number and time bin.

    With ``by_group`` they are taken within each group separately, and the
    result has a ``group`` column.
    """
    def summarize(group: pd.DataFrame) -> pd.Series:
        values = group["emg"].to_numpy()
        n = values.size
        sem = values.std(ddof=1) / math.sqrt(n) if n > 1 else math.nan
        return pd.Series({"mean": values.mean(), "sem": sem, "n_animals": n})

    keys = ["session_number", "group", "time_ms"] if by_group else ["session_number", "time_ms"]
    return (
        traces.groupby(keys)[["emg"]]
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


def _event_times(protocol: Protocol) -> tuple[float, float, float]:
    """CS window start/end and US onset, in ms from CS onset."""
    timing = protocol.timing
    us_onset = timing.us_onset_ms - timing.cs_onset_ms
    return 0.0, us_onset, us_onset  # the CS window runs from CS onset to US onset


def _draw_panel(ax, data: pd.DataFrame, protocol: Protocol,
                colors: dict[str, str] | None = None) -> int:
    """Draw one session's mean ± SEM with the CS fill and US line; return n animals.

    With ``colors`` (plotting by group) each group is its own line and band,
    labelled with the group name for the legend.
    """
    cs_start, cs_end, us_onset = _event_times(protocol)
    ax.axvspan(cs_start, cs_end, color=CS_SHADE, linewidth=0, zorder=0)
    lines = data.groupby("group") if colors else [(None, data)]
    for group, part in lines:
        color = colors[group] if colors else LINE
        t, mean, sem = part["time_ms"], part["mean"], part["sem"]
        plot_sem_band(ax, t, mean, sem, color)
        ax.plot(t, mean, color=color, linewidth=2, zorder=2,
                label=group if colors else None)
    ax.axvline(us_onset, color="black", linestyle="--", linewidth=1, zorder=3)
    return int(data["n_animals"].max())


def _label_events(ax, protocol: Protocol) -> None:
    """Name the CS fill and the US line just above the plot area.

    The labels sit outside the axes (between the panel title and the top
    spine), so no trace can run through them whatever the y range.
    """
    cs_start, cs_end, us_onset = _event_times(protocol)
    label_at = ax.get_xaxis_transform()  # x in data units, y in axes fraction
    ax.text((cs_start + cs_end) / 2, 1.01, "CS", fontsize=10, ha="center",
            va="bottom", transform=label_at, clip_on=False)
    ax.text(us_onset, 1.01, "US", fontsize=10, ha="center", va="bottom",
            transform=label_at, clip_on=False)


def panel_letter(index: int) -> str:
    """Figure panel label for the panel at ``index``: A, B, ... Z, AA, AB, ..."""
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


TITLE_PAD = 18  # points between a panel title and the axes, room for CS/US labels


def plot_psth_by_session(
    psth: pd.DataFrame,
    protocol: Protocol,
    output: Path,
    *,
    y_label: str,
    ncols: int = 4,
    ymax: float | None = None,
    colors: dict[str, str] | None = None,
) -> Path:
    """Small multiples: one panel per session number, shared axes.

    The CS window (CS onset to US onset) is shaded and US onset is a dashed
    line. Writes ``output`` as PNG and an SVG beside it.
    """
    sessions = sorted(psth["session_number"].unique())
    ncols = min(ncols, len(sessions))
    nrows = math.ceil(len(sessions) / ncols)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(4.0 * ncols, 3.4 * nrows), sharex=True, sharey=True,
            squeeze=False,
        )
        # Each panel is labelled with a bold letter (A, B, ...) for use as a
        # figure; the "panel" column of the CSV says which session each one is.
        for index, (ax, number) in enumerate(zip(axes.flat, sessions)):
            _draw_panel(ax, psth[psth["session_number"] == number], protocol, colors)
            ax.set_title(panel_letter(index), loc="left", pad=TITLE_PAD,
                         fontweight="bold", fontsize=14)
            if colors and index % ncols == 0:  # legend on the left-column panels only
                ax.legend(loc="upper left", frameon=False, fontsize=9)

        for ax in axes.flat[len(sessions):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("Time from CS onset (ms)")
        for ax in axes[:, 0]:
            ax.set_ylabel(y_label)
        if ymax is not None:
            axes.flat[0].set_ylim(top=ymax)
        _label_events(axes.flat[0], protocol)  # once, on the first panel

        fig.tight_layout()
        _save(fig, output)
    return output


def plot_psth_session(
    data: pd.DataFrame,
    protocol: Protocol,
    output: Path,
    *,
    letter: str,
    y_label: str,
    ymax: float | None = None,
    colors: dict[str, str] | None = None,
) -> Path:
    """One session's PSTH on its own axes (5 x 4 in, like plot_lifetime_simple.py).

    Labelled with the session's bold panel letter, the same one it has in the
    grid figure.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5, 4))
        _draw_panel(ax, data, protocol, colors)
        ax.set_title(letter, loc="left", pad=TITLE_PAD, fontweight="bold", fontsize=14)
        if colors:
            ax.legend(loc="upper left", frameon=False)
        ax.set_xlabel("Time from CS onset (ms)")
        ax.set_ylabel(y_label)
        if ymax is not None:
            ax.set_ylim(top=ymax)
        _label_events(ax, protocol)
        fig.tight_layout()
        _save(fig, output)
    return output


def _save(fig, output: Path) -> None:
    """Write ``output`` (PNG, 300 dpi) and an SVG beside it, then close the figure."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def make_psth_figures(
    manifest: ProjectManifest,
    preprocessed_dir: str | Path,
    output_dir: str | Path,
    *,
    bin_ms: float = 10.0,
    baseline_subtract: bool = False,
    zscore: bool = False,
    ymax: float | None = None,
    sessions: list[int] | None = None,
    individual: bool = False,
    by_group: bool = False,
    groups: list[str] | None = None,
) -> list[Path]:
    """Write ``psth_<experiment>.png`` and ``psth_<experiment>.csv`` per experiment.

    The CSV holds the plotted values (session_number, time_ms, mean, sem,
    n_animals); ``psth_<experiment>_animals.csv`` holds each animal's trace.
    ``sessions`` limits the plot to those session numbers. With ``individual``
    each session also gets its own figure, ``psth_<experiment>_session<NN>.png``.
    With ``by_group`` each panel has one line per group (mean ± SEM across that
    group's animals) and the files are named ``psth_<experiment>_by_group...``.
    ``groups`` limits the plot to animals in those groups.
    """
    if bin_ms <= 0:
        raise ValueError("bin_ms must be positive.")
    preprocessed_dir, output_dir = Path(preprocessed_dir), Path(output_dir)
    written = []
    for experiment in manifest.experiments:
        protocol = load_protocol(manifest.protocol_path(experiment))
        animals = select_animals(experiment, groups, need_groups=by_group)
        traces = animal_traces(
            manifest, experiment, protocol, preprocessed_dir, bin_ms, baseline_subtract,
            zscore, animals=animals,
        )
        if sessions:
            missing = sorted(set(sessions) - set(traces["session_number"]))
            if missing:
                raise ValueError(
                    f"Experiment {experiment.experiment_id} has no session(s) {missing}."
                )
            traces = traces[traces["session_number"].isin(sessions)]
        psth = psth_by_session(traces, by_group=by_group)
        colors = group_colors(psth["group"]) if by_group else None
        order = {number: panel_letter(i)
                 for i, number in enumerate(sorted(psth["session_number"].unique()))}
        psth.insert(0, "panel", psth["session_number"].map(order))
        stem = f"psth_{experiment.experiment_id}" + ("_by_group" if by_group else "")
        output_dir.mkdir(parents=True, exist_ok=True)
        traces.to_csv(output_dir / f"{stem}_animals.csv", index=False)
        psth.to_csv(output_dir / f"{stem}.csv", index=False)
        if zscore:
            y_label = "z-score"
        elif baseline_subtract:
            y_label = "EMG − baseline"
        else:
            y_label = "EMG Activity (Arbitrary Units)"
        written.append(plot_psth_by_session(
            psth, protocol, output_dir / f"{stem}.png",
            y_label=y_label, ymax=ymax, colors=colors,
        ))
        if individual:
            for number, data in psth.groupby("session_number"):
                written.append(plot_psth_session(
                    data, protocol, output_dir / f"{stem}_session{number:02d}.png",
                    letter=order[number], y_label=y_label, ymax=ymax, colors=colors,
                ))
    return written
