"""Trial-by-trial 3D waterfall: every trial of one session, front to back.

x is time from CS onset (ms), y is trial number in session order (trial 1 at
the front) and z (vertical) is the EMG z-score. Each trial is z-scored against
the session's pooled pre-CS baseline (the same normalization as
``meyer psth --zscore``), then averaged into time bins aligned to CS onset.
Excluded trials (bad, pre-CS blink, past the trial limit) are outlined in
light gray so the session's full sequence stays visible. This is a picture of
the session, not a measurement: use the PSTH and scores for numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from meyer_et_al.analysis.ebcc import load_preprocessed_arrays
from meyer_et_al.manifest import ProjectManifest
from meyer_et_al.preprocessing.cleaning import baseline_window
from meyer_et_al.protocol import Protocol, load_protocol
from meyer_et_al.visualization.plots import (
    LINE, STYLE, bin_trace, plt, zscore_trials,
)

EXCLUDED = "tab:red"  # red for excluded trials


def trial_matrix(npz_path: Path, protocol: Protocol, bin_ms: float
                 ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Binned z-scored trace of every trial in one session.

    Returns (bin centers in ms from CS onset, trials x bins array, trial table).
    The baseline mean and SD come from the included trials only.
    """
    data, bin_width_ms, trials = load_preprocessed_arrays(npz_path)
    included = trials["included"].to_numpy(dtype=bool)
    if not included.any():
        raise ValueError(f"{npz_path.stem}: no included trials to set the baseline.")
    window = baseline_window(protocol, bin_width_ms)
    z = zscore_trials(data, data[included][:, window], npz_path.stem)
    time_ms = np.arange(1, data.shape[1] + 1) * bin_width_ms
    rows = [bin_trace(trial, time_ms, protocol.timing.cs_onset_ms, bin_ms) for trial in z]
    centers = rows[0][0]
    return centers, np.vstack([values for _, values in rows]), trials


def plot_trial_waterfall(
    centers: np.ndarray,
    values: np.ndarray,
    trials: pd.DataFrame,
    output: Path,
    *,
    title: str,
    zmax: float | None = None,
    elev: float = 35,
    azim: float = -60, # Controls the viewing angle along the vertical axis 
) -> Path:
    """Draw a session's trials as a 3D waterfall, trial 1 at the front.

    x is time from CS onset, y is trial number and z (vertical) is the
    z-score. Each trial is an opaque white slice with a black outline, so
    nearer trials hide the ones behind them. Traces are clipped at ``zmax``;
    without it, the 99th percentile of the included trials is used, so a few
    huge peaks don't flatten everything else. ``elev`` and ``azim`` set the
    viewing angle in degrees.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    included = trials["included"].to_numpy(dtype=bool)
    if zmax is None:
        zmax = float(np.nanpercentile(values[included], 99))
    if not zmax > 0:
        raise ValueError("zmax must be positive.")
    shown = np.clip(values, None, zmax)
    floor = min(0.0, float(np.nanmin(shown)))
    n = len(values)

    slices, edges = [], []
    for index in range(n):
        trace = shown[index]
        ok = np.isfinite(trace)
        x, z = centers[ok], trace[ok]
        slices.append([(x[0], floor), *zip(x, z), (x[-1], floor)])
        edges.append(LINE if included[index] else EXCLUDED)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(8, 6.5))
        ax = fig.add_subplot(projection="3d")
        # One collection, so matplotlib depth-sorts the slices against each other.
        polys = [
            [(x, number, z) for x, z in outline]
            for number, outline in zip(range(1, n + 1), slices)
        ]
        ax.add_collection3d(Poly3DCollection(
            polys, facecolors="white", edgecolors=edges, linewidths=0.6,
        ))
        ax.set_xlim(centers[0], centers[-1])
        ax.set_ylim(0.5, n + 0.5)
        ax.set_zlim(floor, zmax)
        ax.set_xlabel("Time from CS onset (ms)", labelpad=10)
        ax.set_ylabel("Trial", labelpad=10)
        ax.set_zlabel("z-score", labelpad=8)
        ax.set_box_aspect((2.0, 1.6, 0.9), zoom=1.1)
        ax.view_init(elev=elev, azim=azim)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_visible(False)
            axis._axinfo["grid"]["linewidth"] = 0
        ax.set_title(title, loc="left")
        note = (f"{int(included.sum())} of {n} trials included (excluded in red); "
                f"clipped at z = {zmax:.3g}")
        ax.text2D(0.0, 0.97, note, fontsize=8, va="top", transform=ax.transAxes)
        # 3D axes leave wide empty margins; crop them away.
        output.parent.mkdir(parents=True, exist_ok=True)
        for path, dpi in ((output, 300), (output.with_suffix(".svg"), None)):
            fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
    return output


def make_trial_waterfalls(
    manifest: ProjectManifest,
    preprocessed_dir: str | Path,
    output_dir: str | Path,
    *,
    sessions: list[int] | None = None,
    animals: list[str] | None = None,
    bin_ms: float = 10.0,
    zmax: float | None = None,
    elev: float = 35,
    azim: float = -60,
) -> list[Path]:
    """Write ``trials_<session_id>.png`` and ``.svg`` for each selected session."""
    if bin_ms <= 0:
        raise ValueError("bin_ms must be positive.")
    preprocessed_dir, output_dir = Path(preprocessed_dir), Path(output_dir)
    written = []
    for experiment in manifest.experiments:
        protocol = load_protocol(manifest.protocol_path(experiment))
        for animal in experiment.animals:
            if animals and animal.animal_id not in animals:
                continue
            for session in animal.sessions:
                if sessions and session.session_number not in sessions:
                    continue
                centers, values, trials = trial_matrix(
                    preprocessed_dir / f"{session.session_id}.npz", protocol, bin_ms
                )
                written.append(plot_trial_waterfall(
                    centers, values, trials,
                    output_dir / f"trials_{session.session_id}.png",
                    title=f"{animal.animal_id}, session {session.session_number}",
                    zmax=zmax, elev=elev, azim=azim,
                ))
    if not written:
        raise ValueError("No sessions match the --animals/--sessions selection.")
    return written
