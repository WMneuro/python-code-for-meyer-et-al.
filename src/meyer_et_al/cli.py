"""Command-line interface for the meyer-et-al codebase.

Run ``meyer --help`` (or ``uv run meyer --help``) to see the available commands.
"""

from __future__ import annotations

import argparse
import sys

from meyer_et_al.manifest import ManifestError, load_manifest
from meyer_et_al.io.readers import ReaderError
from meyer_et_al.manifest_builder import DEFAULT_PATTERN, write_manifest
from meyer_et_al.protocol import ProtocolError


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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
