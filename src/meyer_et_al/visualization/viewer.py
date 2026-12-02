"""Interactive single-trial viewer, the Python version of the trial-by-trial
plot at the end of EBCC_CSV_Amir4_05.m.

Shows one trial of one session at a time with the scoring overlays the
MATLAB plot had, plus the result of ``meyer score`` for that trial:

- the raw trace (same units as the CSV), y axis fixed at 0-5 like MATLAB
- the CR threshold (baseline mean + 0.5) across the CS-US interval, in red
- the bad-trial and pre-CS blink criteria across the baseline window
- the CS window shaded and US onset dashed, as in the PSTH
- CR onset and peak markers when the trial has a CR

Nothing is saved. Keys: right/left (or n/p) next/previous, up/down +-10,
home/end first/last; the Prev/Next buttons step one trial.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import Button

from meyer_et_al.analysis.ebcc import load_preprocessed_arrays, score_trials
from meyer_et_al.protocol import Protocol
from meyer_et_al.visualization.style import CS_SHADE, LINE, STYLE

CATEGORY = {1: "CR", 0: "no CR", -1: "pre-CS blink (rejected)"}
FILTERS = ("all", "included", "cr", "no-cr", "excluded", "bad", "pre-cs-blink")


@dataclass
class SessionTrials:
    """Everything the viewer needs for one session."""

    session_id: str
    data: np.ndarray  # trials x bins, as in the CSV
    time_ms: np.ndarray  # ms from CS onset, one per bin
    scores: pd.DataFrame  # one row per trial, from score_trials


def load_session_trials(npz_path: Path, protocol: Protocol) -> SessionTrials:
    """Load a preprocessed session and score every trial."""
    data, bin_width_ms, trials = load_preprocessed_arrays(npz_path)
    scores = score_trials(data, trials, protocol, bin_width_ms)
    time_ms = np.arange(1, data.shape[1] + 1) * bin_width_ms - protocol.timing.cs_onset_ms
    return SessionTrials(npz_path.stem, data, time_ms, scores)


def select_trials(scores: pd.DataFrame, which: str = "all") -> np.ndarray:
    """Row positions of the trials to step through, for one of FILTERS."""
    included = scores["included"].to_numpy(dtype=bool)
    masks = {
        "all": np.ones(len(scores), dtype=bool),
        "included": included,
        "cr": scores["cr"].to_numpy(dtype=bool),
        "no-cr": included & ~scores["cr"].to_numpy(dtype=bool),
        "excluded": ~included,
        "bad": scores["bad_trial"].to_numpy(dtype=bool),
        "pre-cs-blink": scores["pre_cs_blink"].to_numpy(dtype=bool),
    }
    if which not in masks:
        raise ValueError(f"Unknown filter {which!r}; choose from {', '.join(FILTERS)}.")
    return np.flatnonzero(masks[which])


def describe(row: pd.Series) -> str:
    """One-line status of a trial: category, then why it was excluded."""
    flags = [name for name, column in (("bad trial", "bad_trial"),
                                       ("pre-CS blink", "pre_cs_blink"),
                                       ("past trial limit", "over_trial_limit"))
             if bool(row.get(column, False))]
    status = "excluded: " + ", ".join(flags) if flags else CATEGORY[int(row["category"])]
    if not flags and not bool(row["included"]):
        status = "excluded"
    return status


def score_text(row: pd.Series) -> str:
    """The trial's scores, as shown in the corner of the plot."""
    if not bool(row["included"]):
        return "not scored"
    lines = []
    if bool(row["cr"]):
        lines += [f"CR onset {row['cr_onset_ms']:.0f} ms",
                  f"CR peak {row['cr_peak_ms']:.0f} ms",
                  f"CR amp {row['cr_amp']:.2f}"]
    lines.append(f"UR amp {row['ur_amp']:.2f}")
    if bool(row["startle"]):
        lines.append("startle")
    if bool(row["early_cr"]):
        lines.append("early CR")
    return "\n".join(lines)


class TrialViewer:
    """A matplotlib window that steps through the selected trials of a session."""

    def __init__(self, session: SessionTrials, protocol: Protocol, *,
                 which: str = "all", start_trial: int | None = None,
                 ymax: float = 5.0, title_prefix: str = "") -> None:
        self.session = session
        self.protocol = protocol
        self.rows = select_trials(session.scores, which)
        if not self.rows.size:
            raise ValueError(f"{session.session_id}: no trials match --only {which}.")
        self.which = which
        self.ymax = ymax
        self.title_prefix = title_prefix or session.session_id
        self.position = 0
        if start_trial is not None:
            trial_numbers = session.scores["trial"].to_numpy()[self.rows]
            hits = np.flatnonzero(trial_numbers == start_trial)
            if not hits.size:
                raise ValueError(
                    f"Trial {start_trial} is not in {session.session_id} with --only {which}."
                )
            self.position = int(hits[0])

        with plt.rc_context(STYLE):
            self.fig, self.ax = plt.subplots(figsize=(10, 5.5))
            self.fig.subplots_adjust(bottom=0.2, top=0.86, right=0.97)
            prev_ax = self.fig.add_axes([0.76, 0.03, 0.09, 0.06])
            next_ax = self.fig.add_axes([0.87, 0.03, 0.09, 0.06])
            self.prev_button = Button(prev_ax, "< Prev")
            self.next_button = Button(next_ax, "Next >")
        self.prev_button.on_clicked(lambda _: self.step(-1))
        self.next_button.on_clicked(lambda _: self.step(1))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.show(self.position)

    # navigation ---------------------------------------------------------
    def step(self, delta: int) -> None:
        self.show(self.position + delta)

    def on_key(self, event) -> None:
        moves = {"right": 1, "n": 1, " ": 1, "left": -1, "p": -1,
                 "up": 10, "down": -10, "pageup": 10, "pagedown": -10}
        if event.key in moves:
            self.step(moves[event.key])
        elif event.key == "home":
            self.show(0)
        elif event.key == "end":
            self.show(self.rows.size - 1)

    # drawing ------------------------------------------------------------
    def show(self, position: int) -> None:
        """Draw the trial at ``position`` (clamped) among the selected trials."""
        self.position = int(np.clip(position, 0, self.rows.size - 1))
        index = self.rows[self.position]
        row = self.session.scores.iloc[index]
        with plt.rc_context(STYLE):
            self._draw(index, row)
        self.fig.canvas.draw_idle()

    def _draw(self, index: int, row: pd.Series) -> None:
        ax, timing, thresholds = self.ax, self.protocol.timing, self.protocol.thresholds
        time, trace = self.session.time_ms, self.session.data[index]
        cs_onset = timing.cs_onset_ms
        us_onset = timing.us_onset_ms - cs_onset
        baseline = (timing.baseline_start_ms - cs_onset, 0.0)
        ax.clear()

        ax.axvspan(0, us_onset, color=CS_SHADE, linewidth=0, zorder=0)
        ax.axvline(us_onset, color="black", linestyle="--", linewidth=1, zorder=1)
        ax.plot(time, trace, color=LINE if bool(row["included"]) else "0.55",
                linewidth=1.2, zorder=3)
        ax.plot([0, us_onset], [row["cr_threshold"]] * 2, color="tab:red", linewidth=1.5,
                zorder=4, label=f"CR threshold (baseline + {thresholds.cr_above_baseline:g})")
        ax.plot(baseline, [thresholds.bad_trial] * 2, color="tab:green", linewidth=1.5,
                zorder=4, label=f"bad-trial criterion ({thresholds.bad_trial:g})")
        ax.plot(baseline, [thresholds.pre_cs_blink] * 2, color="black", linewidth=1,
                linestyle="--", zorder=5,
                label=f"pre-CS blink criterion ({thresholds.pre_cs_blink:g})")
        if bool(row["cr"]):
            onset, peak = row["cr_onset_ms"], row["cr_peak_ms"]
            ax.plot(onset, np.interp(onset, time, trace), marker="o", color="tab:red",
                    markersize=7, zorder=6, label="CR onset")
            ax.plot(peak, row["cr_amp"], marker="v", color="tab:red", markersize=8,
                    zorder=6, label="CR peak")

        ax.set_xlim(time[0], time[-1])
        ax.set_ylim(0, self.ymax)
        ax.set_xlabel("Time from CS onset (ms)")
        ax.set_ylabel("EMG (as recorded)")
        label_at = ax.get_xaxis_transform()
        ax.text(us_onset / 2, 1.01, "CS", ha="center", va="bottom", fontsize=10,
                transform=label_at)
        ax.text(us_onset, 1.01, "US", ha="center", va="bottom", fontsize=10,
                transform=label_at)
        ax.text(0.99, 0.97, score_text(row), transform=ax.transAxes, ha="right",
                va="top", fontsize=10, family="monospace")
        ax.legend(loc="upper left", frameon=False, fontsize=9)

        part = f", file {row['file_id']} trial {row['file_trial']}" if "file_id" in row else ""
        shown = "" if self.which == "all" else f" [{self.which} only]"
        self.fig.suptitle(
            f"{self.title_prefix}: trial {row['trial']} "
            f"({self.position + 1} of {self.rows.size}{shown}){part}\n{describe(row)}",
            x=0.06, ha="left", fontsize=12,
        )


def view_session(npz_path: Path, protocol: Protocol, **options) -> TrialViewer:
    """Open the viewer on one preprocessed session and block until it is closed."""
    if plt.get_backend().lower() in {"agg", "pdf", "svg", "ps", "cairo", "template"}:
        raise RuntimeError(
            f"Matplotlib is using the non-interactive '{plt.get_backend()}' backend, "
            "so no window can open. Run this from a desktop session; on Linux, "
            "install tkinter (python3-tk) or set MPLBACKEND=QtAgg."
        )
    viewer = TrialViewer(load_session_trials(npz_path, protocol), protocol, **options)
    plt.show()
    return viewer
