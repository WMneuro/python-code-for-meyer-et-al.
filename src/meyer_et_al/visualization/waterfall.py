"""Trial-by-trial 3D waterfall: every trial of one session, front to back.

x is time from CS onset (ms), y is trial number in session order (trial 1 at
the front) and z (vertical) is the EMG z-score. Each trial is z-scored against
the session's pooled pre-CS baseline (the same normalization as
``meyer psth --zscore``), then averaged into time bins aligned to CS onset.
With ``raw`` the signal is plotted as recorded (0-5) instead of z-scored.
Excluded trials (bad, pre-CS blink, past the trial limit) are outlined in
red so the session's full sequence stays visible. With ``cr_only`` the
time axis is cut to the protocol's CR window (end of the early period to US
onset, as in scoring), so the UR is left out and the CRs set the height. This is a picture of
the session, not a measurement: use the PSTH and scores for numbers.

By group, each trace is instead the mean, at that trial number, of the
group's animals whose trial was included; a trial number no animal kept is
left out.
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
    LINE, STYLE, bin_trace, plt, select_animals, zscore_trials,
)

EXCLUDED = "tab:red"  # red for excluded trials


def trial_matrix(npz_path: Path, protocol: Protocol, bin_ms: float, *,
                 raw: bool = False, cr_only: bool = False,
                 ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Binned z-scored (or, with ``raw``, unnormalized) trace of every trial.

    Returns (bin centers in ms from CS onset, trials x bins array, trial table).
    The baseline mean and SD come from the included trials only. With
    ``cr_only`` only the bins that lie wholly inside the CR window are kept.
    """
    data, bin_width_ms, trials = load_preprocessed_arrays(npz_path)
    if raw:
        z = data
    else:
        included = trials["included"].to_numpy(dtype=bool)
        if not included.any():
            raise ValueError(f"{npz_path.stem}: no included trials to set the baseline.")
        window = baseline_window(protocol, bin_width_ms)
        z = zscore_trials(data, data[included][:, window], npz_path.stem)
    time_ms = np.arange(1, data.shape[1] + 1) * bin_width_ms
    rows = [bin_trace(trial, time_ms, protocol.timing.cs_onset_ms, bin_ms) for trial in z]
    centers = rows[0][0]
    values = np.vstack([values for _, values in rows])
    if cr_only:
        start, end = cr_window_ms(protocol)
        keep = (centers - bin_ms / 2 >= start - 1e-9) & (centers + bin_ms / 2 <= end + 1e-9)
        if not keep.any():
            raise ValueError(f"--bin-ms {bin_ms:g} is wider than the CR window.")
        centers, values = centers[keep], values[:, keep]
    return centers, values, trials


def cr_window_ms(protocol: Protocol) -> tuple[float, float]:
    """The CR scoring window in ms from CS onset: end of the early period to US onset.

    Same window as ``scoring_windows(...)["cr"]`` (CS1early .. US1onset in
    EBCC_CSV.m); with the EBCC protocol that is 80-475 ms.
    """
    timing = protocol.timing
    return (timing.early_end_ms - timing.cs_onset_ms,
            timing.us_onset_ms - timing.cs_onset_ms)


def group_trial_matrix(matrices: list[tuple[np.ndarray, np.ndarray, pd.DataFrame]]
                       ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Average several animals' trial matrices trial by trial.

    Only included trials count. Sessions can have different numbers of
    trials; the result is as long as the longest. The returned table has
    ``included`` (at least one animal kept that trial) and ``n_animals``.
    """
    centers = matrices[0][0]
    n_trials = max(len(values) for _, values, _ in matrices)
    stack = np.full((len(matrices), n_trials, centers.size), np.nan)
    for row, (_, values, trials) in enumerate(matrices):
        kept = trials["included"].to_numpy(dtype=bool)
        stack[row, : len(values)][kept] = values[kept]
    counts = np.isfinite(stack[:, :, 0]).sum(axis=0)
    with np.errstate(invalid="ignore"):  # trial numbers no animal kept: all NaN
        mean = np.nanmean(stack, axis=0) if counts.any() else stack[0]
    table = pd.DataFrame({"trial": np.arange(1, n_trials + 1),
                          "included": counts > 0, "n_animals": counts})
    return centers, mean, table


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
    fill: bool = False,
    z_label: str = "z-score",
) -> Path:
    """Draw a session's trials as a 3D waterfall, trial 1 at the front.

    x is time from CS onset, y is trial number and z (vertical) is the
    z-score (``z_label``). Each trial is a plain line (black, red if excluded) with no fill
    underneath; with ``fill`` each trace is filled white down to the floor
    instead, so nearer trials hide the ones behind them. Traces are clipped at ``zmax``
    (``math.inf`` turns clipping off);
    without it, the 99th percentile of the included trials is used, so a few
    huge peaks don't flatten everything else. ``elev`` and ``azim`` set the
    viewing angle in degrees.
    """
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    included = trials["included"].to_numpy(dtype=bool)
    if zmax is None:
        zmax = float(np.nanpercentile(values[included], 99))
    if not zmax > 0:
        raise ValueError("zmax must be positive.")
    clipped = np.isfinite(zmax)  # zmax = inf (--no-clip) draws every peak in full
    shown = np.clip(values, None, zmax) if clipped else values
    top = zmax if clipped else float(np.nanmax(values))
    floor = min(0.0, float(np.nanmin(shown)))
    n = len(values)

    lines, colors = [], []
    for index in range(n):
        trace = shown[index]
        ok = np.isfinite(trace)
        if not ok.any():
            continue  # nothing to draw for this trial (group mean with no animals)
        lines.append(np.column_stack([centers[ok], np.full(ok.sum(), index + 1), trace[ok]]))
        colors.append(LINE if included[index] else EXCLUDED)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(8, 6.5))
        ax = fig.add_subplot(projection="3d")
        if fill:
            # White polygons down to the floor, in one collection so matplotlib
            # depth-sorts them and nearer trials hide the ones behind.
            polys = [np.vstack([[line[0, 0], line[0, 1], floor], line,
                                [line[-1, 0], line[-1, 1], floor]]) for line in lines]
            ax.add_collection3d(Poly3DCollection(
                polys, facecolors="white", edgecolors=colors, linewidths=0.6,
            ))
        else:
            # Plain lines, no fill underneath: the usual neuroscience waterfall.
            ax.add_collection3d(Line3DCollection(lines, colors=colors, linewidths=0.6))
        ax.set_xlim(centers[0], centers[-1])
        ax.set_ylim(0.5, n + 0.5)
        ax.set_zlim(floor, top)
        ax.set_xlabel("Time from CS onset (ms)", labelpad=10)
        ax.set_ylabel("Trial", labelpad=10)
        ax.set_zlabel(z_label, labelpad=8)
        ax.set_box_aspect((2.0, 1.6, 0.9), zoom=1.1)
        ax.view_init(elev=elev, azim=azim)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_visible(False)
            axis._axinfo["grid"]["linewidth"] = 0
        ax.set_title(title, loc="left")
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
    by_group: bool = False,
    groups: list[str] | None = None,
    fill: bool = False,
    raw: bool = False,
    cr_only: bool = False,
) -> list[Path]:
    """Write ``trials_<session_id>.png`` and ``.svg`` for each selected session.

    With ``by_group``, one figure per group and session number instead,
    ``trials_<group>_S<NN>.png``, averaging the group's animals trial by
    trial. ``groups`` limits either mode to animals in those groups. With
    ``raw`` the signal is not z-scored and file names end in ``_raw``. With
    ``cr_only`` only the CR window is drawn (no UR) and file names end in ``_cr``.
    """
    if bin_ms <= 0:
        raise ValueError("bin_ms must be positive.")
    preprocessed_dir, output_dir = Path(preprocessed_dir), Path(output_dir)
    written = []
    for experiment in manifest.experiments:
        protocol = load_protocol(manifest.protocol_path(experiment))
        chosen = [a for a in select_animals(experiment, groups, need_groups=by_group)
                  if not animals or a.animal_id in animals]
        if by_group:
            written += _group_waterfalls(chosen, preprocessed_dir, output_dir, protocol,
                                         sessions=sessions, bin_ms=bin_ms, zmax=zmax,
                                         elev=elev, azim=azim, fill=fill, raw=raw,
                                         cr_only=cr_only)
            continue
        for animal in chosen:
            for session in animal.sessions:
                if sessions and session.session_number not in sessions:
                    continue
                centers, values, trials = trial_matrix(
                    preprocessed_dir / f"{session.session_id}.npz", protocol, bin_ms,
                    raw=raw, cr_only=cr_only,
                )
                written.append(plot_trial_waterfall(
                    centers, values, trials,
                    output_dir / f"trials_{session.session_id}{_suffix(raw, cr_only)}.png",
                    title=f"{animal.animal_id}, session {session.session_number}",
                    zmax=zmax, elev=elev, azim=azim, fill=fill, z_label=_z_label(raw),
                ))
    if not written:
        raise ValueError("No sessions match the --animals/--sessions/--group selection.")
    return written


def _group_waterfalls(animals, preprocessed_dir: Path, output_dir: Path,
                      protocol: Protocol, *, sessions, bin_ms, zmax, elev, azim,
                      fill=False, raw=False, cr_only=False) -> list[Path]:
    """One trial-by-trial group-mean waterfall per group and session number."""
    by_key: dict[tuple[str, int], list] = {}
    for animal in animals:
        for session in animal.sessions:
            if sessions and session.session_number not in sessions:
                continue
            by_key.setdefault((animal.group, session.session_number), []).append(
                preprocessed_dir / f"{session.session_id}.npz"
            )
    written = []
    for (group, number), paths in sorted(by_key.items()):
        centers, values, table = group_trial_matrix(
            [trial_matrix(path, protocol, bin_ms, raw=raw, cr_only=cr_only) for path in paths]
        )
        written.append(plot_trial_waterfall(
            centers, values, table,
            output_dir / f"trials_{_safe(group)}_S{number:02d}{_suffix(raw, cr_only)}.png",
            title=f"{group}, session {number} (n = {len(paths)} animals)",
            zmax=zmax, elev=elev, azim=azim, fill=fill, z_label=_z_label(raw),
        ))
    return written


def _safe(name: str) -> str:
    """A group name made safe for a file name."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def _suffix(raw: bool, cr_only: bool = False) -> str:
    """File-name ending, so raw or CR-only figures don't overwrite the default ones."""
    return ("_raw" if raw else "") + ("_cr" if cr_only else "")


def _z_label(raw: bool) -> str:
    return "EMG Activity (Arbitrary Units)" if raw else "z-score"
