"""Build a manifest automatically by scanning a data folder.

Each data file name is matched against a regular expression with named groups:

- ``animal``  (required): the animal ID, e.g. ``R301``
- ``session`` (required): the session number, e.g. ``12``
- ``part``    (optional): a suffix for sessions recorded in several files,
  e.g. ``B`` in ``R305_Session1B.csv``

Files that share an animal and session number become one session with
several files. An optional CSV with columns ``animal_id`` and ``group`` gives
each animal its experimental group. The result is an ordinary manifest YAML file that can be
checked and edited by hand afterwards.
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from meyer_et_al.manifest import SCHEMA_VERSION, ManifestError, manifest_from_dict

# Matches names like R301_Session1.csv and R305_Session1B.csv.
DEFAULT_PATTERN = r"^(?P<animal>[A-Za-z]+\d+)_Session(?P<session>\d+)(?P<part>[A-Za-z]?)$"


@dataclass(frozen=True)
class ScannedFile:
    animal: str
    session: int
    part: str
    relative_path: Path


@dataclass(frozen=True)
class ScanResult:
    files: list[ScannedFile]
    skipped: list[Path]


def scan_data_folder(
    data_dir: str | Path,
    pattern: str = DEFAULT_PATTERN,
    glob: str = "*.csv",
) -> ScanResult:
    """Find data files and parse animal, session and part from their names.

    The pattern is matched against the file name without its extension.
    Files that do not match are returned in ``skipped`` rather than failing.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise ManifestError(f"Data folder not found: {data_dir}")

    regex = re.compile(pattern)
    missing_groups = {"animal", "session"} - set(regex.groupindex)
    if missing_groups:
        raise ManifestError(
            "Filename pattern needs named groups (?P<animal>...) and "
            f"(?P<session>...); missing: {', '.join(sorted(missing_groups))}."
        )

    files: list[ScannedFile] = []
    skipped: list[Path] = []
    for path in sorted(data_dir.rglob(glob)):
        if not path.is_file():
            continue
        relative = path.relative_to(data_dir)
        match = regex.match(path.stem)
        if match is None:
            skipped.append(relative)
            continue
        files.append(
            ScannedFile(
                animal=match["animal"],
                session=int(match["session"]),
                part=(match.groupdict().get("part") or "").upper(),
                relative_path=relative,
            )
        )
    return ScanResult(files=files, skipped=skipped)


def load_groups(path: str | Path) -> dict[str, str]:
    """Read an animal -> group table: a CSV with columns animal_id and group."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ManifestError(f"Group file {path} not found.")
    with path.open(encoding="utf-8-sig", newline="") as stream:  # -sig: Excel's BOM
        reader = csv.DictReader(stream)
        columns = {name.strip() for name in reader.fieldnames or ()}
        if not {"animal_id", "group"} <= columns:
            raise ManifestError(
                f"{path} needs columns animal_id and group; it has {sorted(columns)}."
            )
        groups: dict[str, str] = {}
        for line, row in enumerate(reader, start=2):
            row = {key.strip(): (value or "").strip() for key, value in row.items() if key}
            animal, group = row["animal_id"], row["group"]
            if not animal and not group:
                continue  # blank line
            if not animal or not group:
                raise ManifestError(f"{path} line {line}: animal_id and group are both required.")
            if animal in groups and groups[animal] != group:
                raise ManifestError(
                    f"{path} line {line}: {animal} is listed twice with different groups "
                    f"({groups[animal]}, {group})."
                )
            groups[animal] = group
    if not groups:
        raise ManifestError(f"{path} lists no animals.")
    return groups


def _natural_key(text: str) -> list[Any]:
    """Sort key so that R2 comes before R10."""
    return [int(chunk) if chunk.isdigit() else chunk for chunk in re.split(r"(\d+)", text)]


def build_manifest_dict(
    scanned: list[ScannedFile],
    *,
    data_root: Path,
    project_id: str,
    project_name: str,
    experiment_id: str,
    experiment_name: str,
    protocol_config: Path,
    role: str,
    groups: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Group scanned files into animals and sessions, as manifest data.

    With ``groups``, every animal must have a group; animals missing from it
    are an error, so none is left out of a group comparison by accident.
    """
    if not scanned:
        raise ManifestError("No data files matched the filename pattern.")
    if groups is not None:
        missing = sorted({item.animal for item in scanned} - set(groups), key=_natural_key)
        if missing:
            raise ManifestError(f"No group given for animal(s): {', '.join(missing)}.")

    grouped: dict[str, dict[int, list[ScannedFile]]] = {}
    for item in scanned:
        grouped.setdefault(item.animal, {}).setdefault(item.session, []).append(item)

    animals = []
    for animal_id in sorted(grouped, key=_natural_key):
        sessions = []
        for number in sorted(grouped[animal_id]):
            # A file with no part letter is the first part, so it sorts as "A".
            parts = sorted(grouped[animal_id][number], key=lambda f: f.part or "A")
            labels = [f.part or "A" for f in parts]
            if len(set(labels)) != len(labels):
                names = ", ".join(str(f.relative_path) for f in parts)
                raise ManifestError(
                    f"{animal_id} session {number} has files that cannot be told "
                    f"apart: {names}."
                )

            files = []
            for item, label in zip(parts, labels):
                entry: dict[str, Any] = {
                    "file_id": item.relative_path.with_suffix("").as_posix().replace("/", "_"),
                    "path": item.relative_path.as_posix(),
                    "role": role,
                }
                if len(parts) > 1 or item.part:
                    entry["metadata"] = {"part": label}
                files.append(entry)

            sessions.append(
                {
                    "session_id": f"{animal_id}_S{number:02d}",
                    "session_number": number,
                    "files": files,
                }
            )
        animal: dict[str, Any] = {"animal_id": animal_id}
        if groups is not None:
            animal["group"] = groups[animal_id]
        animal["sessions"] = sessions
        animals.append(animal)

    return {
        "schema_version": SCHEMA_VERSION,
        "project": {"id": project_id, "name": project_name},
        "data": {"root": data_root.as_posix()},
        "experiments": [
            {
                "experiment_id": experiment_id,
                "name": experiment_name,
                "protocol": {"config": protocol_config.as_posix()},
                "animals": animals,
            }
        ],
    }


HEADER = """\
# Generated by `meyer make-manifest`. You can edit this file by hand.
# Check it with: uv run meyer validate {name} --check-files
# Paths: data.root and protocol.config are relative to this file;
# each file path is relative to data.root.

"""


def write_manifest(
    output: str | Path,
    data_dir: str | Path,
    *,
    pattern: str = DEFAULT_PATTERN,
    glob: str = "*.csv",
    project_id: str = "meyer-et-al",
    project_name: str = "Meyer et al.",
    experiment_id: str = "ebcc",
    experiment_name: str = "Eyeblink conditioning",
    protocol: str | Path = "protocols/ebcc.yaml",
    role: str = "emg",
    overwrite: bool = False,
    groups: dict[str, str] | None = None,
) -> ScanResult:
    """Scan ``data_dir`` and write a manifest YAML file to ``output``.

    ``protocol`` is relative to the output file's folder, like in the manifest.
    The manifest is validated before it is written. Returns the scan result,
    so the caller can report which files were skipped.
    """
    output = Path(output).expanduser().resolve()
    if output.exists() and not overwrite:
        raise ManifestError(f"{output} already exists; use --force to replace it.")

    data_dir = Path(data_dir).expanduser().resolve()
    try:
        data_root = Path(os.path.relpath(data_dir, output.parent))
    except ValueError as exc:  # Windows: different drives
        raise ManifestError(
            "The data folder must be on the same drive as the manifest."
        ) from exc

    result = scan_data_folder(data_dir, pattern=pattern, glob=glob)
    data = build_manifest_dict(
        result.files,
        data_root=data_root,
        project_id=project_id,
        project_name=project_name,
        experiment_id=experiment_id,
        experiment_name=experiment_name,
        protocol_config=Path(protocol),
        role=role,
        groups=groups,
    )

    # Validate with the same rules used when loading.
    manifest_from_dict(data, output)

    text = HEADER.format(name=output.name) + yaml.safe_dump(
        data, sort_keys=False, allow_unicode=True
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return result
