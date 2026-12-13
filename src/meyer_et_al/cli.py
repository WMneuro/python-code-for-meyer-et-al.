"""Command-line interface for the meyer-et-al codebase.

Run ``meyer --help`` (or ``uv run meyer --help``) to see the available commands.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from meyer_et_al.manifest import ManifestError, load_manifest
from meyer_et_al.io.readers import ReaderError
from meyer_et_al.manifest_builder import DEFAULT_PATTERN, load_groups, write_manifest
from meyer_et_al.protocol import ProtocolError, load_protocol


def _validate(args: argparse.Namespace) -> int:
    """Load a manifest and report whether it is valid."""
    try:
        manifest = load_manifest(args.manifest, validate_paths=args.check_files)
    except (ManifestError, FileNotFoundError) as exc:
        print(f"Invalid manifest: {exc}", file=sys.stderr)
        return 1

    n_files = sum(1 for _ in manifest.iter_files())
    print(
        f"Manifest OK: {len(manifest.experiments)} experiment(s), "
        f"{n_files} data file(s)."
    )
    return 0


def _make_manifest(args: argparse.Namespace) -> int:
    """Scan a data folder and write a manifest file."""
    try:
        groups = load_groups(args.groups) if args.groups else None
        result = write_manifest(
            args.output,
            args.data_dir,
            pattern=args.pattern,
            glob=args.glob,
            project_id=args.project_id,
            project_name=args.project_name,
            experiment_id=args.experiment_id,
            experiment_name=args.experiment_name,
            protocol=args.protocol,
            role=args.role,
            overwrite=args.force,
            groups=groups,
        )
    except ManifestError as exc:
        print(f"Could not make manifest: {exc}", file=sys.stderr)
        return 1

    animals = {f.animal for f in result.files}
    sessions = {(f.animal, f.session) for f in result.files}
    print(
        f"Wrote {args.output}: {len(animals)} animal(s), {len(sessions)} "
        f"session(s), {len(result.files)} file(s)."
    )
    if groups is not None:
        counts: dict[str, int] = {}
        for animal in animals:
            counts[groups[animal]] = counts.get(groups[animal], 0) + 1
        print("Groups: " + ", ".join(f"{g} ({n})" for g, n in sorted(counts.items())))
        unused = sorted(set(groups) - animals)
        if unused:
            print(f"Note: {args.groups} lists animal(s) with no data files: "
                  f"{', '.join(unused)}")
    if result.skipped:
        print(f"Skipped {len(result.skipped)} file(s) whose names did not match:")
        for path in result.skipped:
            print(f"  - {path}")
    return 0


def _preprocess(args: argparse.Namespace) -> int:
    """Preprocess every session in a manifest and save the results."""
    from meyer_et_al.preprocessing.preprocess import preprocess_manifest

    try:
        manifest = load_manifest(args.manifest, validate_paths=True)
        summary = preprocess_manifest(manifest, args.output)
    except (ManifestError, ReaderError, ProtocolError, FileNotFoundError) as exc:
        print(f"Preprocessing failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Preprocessed {len(summary)} session(s), {int(summary['n_trials'].sum())} "
        f"trial(s); {int(summary['n_bad'].sum())} bad trial(s) and "
        f"{int(summary['n_over_trial_limit'].sum())} trial(s) past the trial limit. "
        f"Results are in {args.output}"
    )
    return 0


def _score(args: argparse.Namespace) -> int:
    """Score every session in a manifest from its preprocessed files."""
    from meyer_et_al.analysis.ebcc import score_manifest

    try:
        manifest = load_manifest(args.manifest)
        summary = score_manifest(manifest, args.preprocessed, args.output)
    except (ManifestError, ProtocolError, FileNotFoundError, ValueError) as exc:
        print(f"Scoring failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Scored {len(summary)} session(s), {int(summary['n_scored'].sum())} trial(s), "
        f"{int(summary['n_cr'].sum())} CR(s). Results are in {args.output}"
    )
    return 0


def _psth(args: argparse.Namespace) -> int:
    """Plot PSTHs grouped by session number."""
    from meyer_et_al.visualization.plots import make_psth_figures

    try:
        manifest = load_manifest(args.manifest)
        written = make_psth_figures(
            manifest, args.preprocessed, args.output,
            bin_ms=args.bin_ms, baseline_subtract=args.baseline_subtract,
            zscore=args.zscore, ymax=args.ymax, sessions=args.sessions,
            individual=args.individual, by_group=args.by_group, groups=args.group,
        )
    except (ManifestError, ProtocolError, FileNotFoundError, ValueError) as exc:
        print(f"PSTH failed: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"Wrote {path} and {path.with_suffix('.svg').name}")
    print(f"Plotted data is in the .csv files beside them in {args.output}")
    return 0


def _trials(args: argparse.Namespace) -> int:
    """Plot every trial of each selected session as a 3D waterfall."""
    from meyer_et_al.visualization.waterfall import make_trial_waterfalls

    try:
        manifest = load_manifest(args.manifest)
        written = make_trial_waterfalls(
            manifest, args.preprocessed, args.output, sessions=args.sessions,
            animals=args.animals, bin_ms=args.bin_ms,
            zmax=float("inf") if args.no_clip else args.zmax,
            elev=args.elev, azim=args.azim, by_group=args.by_group, groups=args.group,
            fill=args.fill, raw=args.raw, cr_only=args.cr_only,
        )
    except (ManifestError, ProtocolError, FileNotFoundError, ValueError) as exc:
        print(f"Trial plot failed: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"Wrote {path} and {path.with_suffix('.svg').name}")
    return 0


def _view(args: argparse.Namespace) -> int:
    """Open the interactive single-trial viewer on one session."""
    from meyer_et_al.visualization.viewer import view_session

    try:
        manifest = load_manifest(args.manifest)
        found = [
            (experiment, session)
            for experiment in manifest.experiments
            for animal in experiment.animals
            for session in animal.sessions
            if session.session_id == args.session
        ]
        if not found:
            known = [s.session_id for e in manifest.experiments for a in e.animals
                     for s in a.sessions]
            raise ValueError(
                f"No session {args.session!r} in the manifest (e.g. {', '.join(known[:3])})."
            )
        experiment, session = found[0]
        protocol = load_protocol(manifest.protocol_path(experiment))
        view_session(
            Path(args.preprocessed) / f"{session.session_id}.npz", protocol,
            which=args.only, start_trial=args.trial, ymax=args.ymax,
        )
    except (ManifestError, ProtocolError, FileNotFoundError, ValueError,
            RuntimeError) as exc:
        print(f"Viewer failed: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meyer", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="Check a manifest file.")
    validate.add_argument("manifest", help="Path to the manifest YAML file.")
    validate.add_argument(
        "--check-files",
        action="store_true",
        help="Also require every referenced data and protocol file to exist.",
    )
    validate.set_defaults(func=_validate)

    make = commands.add_parser(
        "make-manifest",
        help="Scan a data folder and write a manifest file.",
    )
    make.add_argument("data_dir", help="Folder that holds the data files.")
    make.add_argument(
        "-o", "--output", default="manifest.yaml",
        help="Manifest file to write (default: manifest.yaml).",
    )
    make.add_argument(
        "--force", action="store_true", help="Replace the output file if it exists."
    )
    make.add_argument(
        "--pattern", default=DEFAULT_PATTERN,
        help="Regex for file names (without extension), with named groups "
        "animal, session and optionally part. Default matches R301_Session1B.",
    )
    make.add_argument("--glob", default="*.csv", help="Which files to scan (default: *.csv).")
    make.add_argument("--project-id", default="meyer-et-al")
    make.add_argument("--project-name", default="Meyer et al.")
    make.add_argument("--experiment-id", default="ebcc")
    make.add_argument("--experiment-name", default="Eyeblink conditioning")
    make.add_argument(
        "--protocol", default="protocols/ebcc.yaml",
        help="Protocol file, relative to the manifest's folder.",
    )
    make.add_argument("--role", default="emg", help="Role given to every file (default: emg).")
    make.add_argument(
        "--groups", default=None, metavar="CSV",
        help="CSV with columns animal_id and group; every animal must be listed.",
    )
    make.set_defaults(func=_make_manifest)

    prep = commands.add_parser(
        "preprocess",
        help="Read and screen every session in a manifest, and save the results.",
    )
    prep.add_argument("manifest", help="Path to the manifest YAML file.")
    prep.add_argument(
        "-o", "--output", default="src/outputs/preprocessed",
        help="Folder for the results (default: src/outputs/preprocessed).",
    )
    prep.set_defaults(func=_preprocess)

    score = commands.add_parser(
        "score",
        help="Score CRs and URs for every session (run preprocess first).",
    )
    score.add_argument("manifest", help="Path to the manifest YAML file.")
    score.add_argument(
        "-i", "--preprocessed", default="src/outputs/preprocessed",
        help="Folder with preprocess results (default: src/outputs/preprocessed).",
    )
    score.add_argument(
        "-o", "--output", default="src/outputs/scores",
        help="Folder for the results (default: src/outputs/scores).",
    )
    score.set_defaults(func=_score)

    psth = commands.add_parser(
        "psth",
        help="Plot EMG PSTHs grouped by session number, mean ± SEM across animals.",
    )
    psth.add_argument("manifest", help="Path to the manifest YAML file.")
    psth.add_argument(
        "-i", "--preprocessed", default="src/outputs/preprocessed",
        help="Folder with preprocess results (default: src/outputs/preprocessed).",
    )
    psth.add_argument(
        "-o", "--output", default="src/outputs/figures",
        help="Folder for the figure and its data (default: src/outputs/figures).",
    )
    psth.add_argument(
        "--bin-ms", type=float, default=10.0, help="Bin size in ms (default: 10)."
    )
    normalize = psth.add_mutually_exclusive_group()
    normalize.add_argument(
        "--baseline-subtract", action="store_true",
        help="Subtract each trial's pre-CS baseline mean before averaging.",
    )
    normalize.add_argument(
        "--zscore", action="store_true",
        help="Z-score each animal's session against its pooled pre-CS baseline "
        "(mean and SD of the 200-500 ms window across included trials).",
    )
    psth.add_argument(
        "--ymax", type=float, default=None,
        help="Top of the y-axis, e.g. 1.5 to zoom in on CRs below the UR peak.",
    )
    psth.add_argument(
        "--sessions", type=int, nargs="+", default=None, metavar="N",
        help="Only plot these session numbers, e.g. --sessions 1 5 10 (default: all).",
    )
    psth.add_argument(
        "--individual", action="store_true",
        help="Also write one figure per session, psth_<experiment>_session<NN>.png.",
    )
    psth.add_argument(
        "--by-group", action="store_true",
        help="One line per group in each panel (mean ± SEM within the group); "
        "writes psth_<experiment>_by_group.png. Needs groups in the manifest.",
    )
    psth.add_argument(
        "--group", nargs="+", default=None, metavar="NAME",
        help="Only plot animals in these groups, e.g. --group control.",
    )
    psth.set_defaults(func=_psth)

    trials = commands.add_parser(
        "trials",
        help="Plot every trial of a session as a 3D waterfall (z-scored, or --raw), "
        "trial 1 in front.",
    )
    trials.add_argument("manifest", help="Path to the manifest YAML file.")
    trials.add_argument(
        "-i", "--preprocessed", default="src/outputs/preprocessed",
        help="Folder with preprocess results (default: src/outputs/preprocessed).",
    )
    trials.add_argument(
        "-o", "--output", default="src/outputs/figures/trials",
        help="Folder for the figures (default: src/outputs/figures/trials).",
    )
    trials.add_argument(
        "--sessions", type=int, nargs="+", default=None, metavar="N",
        help="Session numbers to plot, e.g. --sessions 11 (default: all).",
    )
    trials.add_argument(
        "--animals", nargs="+", default=None, metavar="ID",
        help="Animals to plot, e.g. --animals R301 R303 (default: all).",
    )
    trials.add_argument(
        "--bin-ms", type=float, default=10.0, help="Bin size in ms (default: 10)."
    )
    clip = trials.add_mutually_exclusive_group()
    clip.add_argument(
        "--zmax", type=float, default=None,
        help="Clip traces at this height, in z-score (or signal units with --raw) "
        "(default: 99th percentile of the session's included trials).",
    )
    clip.add_argument(
        "--no-clip", action="store_true",
        help="Draw every peak in full (the UR then sets the height).",
    )
    trials.add_argument(
        "--raw", action="store_true",
        help="Plot the signal as recorded (0-5) instead of z-scoring it; "
        "writes trials_<session_id>_raw.png.",
    )
    trials.add_argument(
        "--cr-only", action="store_true",
        help="Plot only the CR window from the protocol (end of the early period to "
        "US onset, 80-475 ms after CS onset for ebcc), so the UR is left out; "
        "writes trials_<session_id>_cr.png.",
    )
    trials.add_argument(
        "--fill", action="store_true",
        help="Fill each trace white down to the floor, so nearer trials hide the "
        "ones behind (default: plain lines, no fill).",
    )
    trials.add_argument(
        "--elev", type=float, default=35,
        help="Viewing height in degrees above the floor (default: 35).",
    )
    trials.add_argument(
        "--azim", type=float, default=-60,
        help="Viewing direction in degrees around the vertical axis (default: -60).",
    )
    trials.add_argument(
        "--by-group", action="store_true",
        help="One figure per group and session, each trial the mean across the "
        "group's animals; writes trials_<group>_S<NN>.png. Needs groups in the manifest.",
    )
    trials.add_argument(
        "--group", nargs="+", default=None, metavar="NAME",
        help="Only plot animals in these groups, e.g. --group control.",
    )
    trials.set_defaults(func=_trials)

    view = commands.add_parser(
        "view",
        help="Step through one session's trials in a window (nothing is saved).",
    )
    view.add_argument("manifest", help="Path to the manifest YAML file.")
    view.add_argument("session", help="Session id from the manifest, e.g. R301_S05.")
    view.add_argument(
        "-i", "--preprocessed", default="src/outputs/preprocessed",
        help="Folder with preprocess results (default: src/outputs/preprocessed).",
    )
    view.add_argument("--trial", type=int, default=None, help="Trial number to open on.")
    view.add_argument(
        "--only", default="all", metavar="WHICH",
        help="Step through only these trials: all, included, cr, no-cr, excluded, "
        "bad or pre-cs-blink (default: all).",
    )
    view.add_argument(
        "--ymax", type=float, default=5.0,
        help="Top of the y axis (default: 5, the recording's full range).",
    )
    view.set_defaults(func=_view)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
