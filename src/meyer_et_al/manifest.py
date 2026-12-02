"""Load and validate project manifests.

The manifest describes project data organization. Experimental procedures
belong in protocol configuration files, analysis settings belong elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml


SCHEMA_VERSION = "1.0"


class ManifestError(ValueError):
    """Base exception for manifest loading and validation errors."""


class ManifestValidationError(ManifestError):
    """Raised when a manifest does not conform to the supported schema."""


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestValidationError(f"{location} must be a mapping.")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestValidationError(f"{location} must be a non-empty string.")
    return value.strip()


def _metadata(value: Any, location: str) -> dict[str, Any]:
    if value is None:
        return {}
    result = dict(_mapping(value, location))
    if not all(isinstance(key, str) for key in result):
        raise ManifestValidationError(f"{location} keys must be strings.")
    return result


def _non_empty_list(value: Any, location: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ManifestValidationError(f"{location} must be a non-empty list.")
    return value


def _unique(values: list[str], location: str) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    if duplicates:
        names = ", ".join(sorted(duplicates))
        raise ManifestValidationError(f"Duplicate {location}: {names}.")


def _delimiter(value: Any, location: str) -> str:
    """Parse a delimiter without stripping it, so a tab ("\\t") is allowed."""
    if not isinstance(value, str) or value == "":
        raise ManifestValidationError(f"{location} must be a non-empty string.")
    return value


def _relative_path(value: Any, location: str) -> Path:
    """Parse a non-empty relative path from the manifest."""
    path = Path(_string(value, location))
    if path.is_absolute():
        raise ManifestValidationError(f"{location} must be a relative path.")
    return path


@dataclass(frozen=True)
class ProjectInfo:
    """Descriptive information about the overall research project."""

    id: str
    name: str
    description: str | None = None


@dataclass(frozen=True)
class DataConfig:
    """Default settings and root directory for source data."""

    root: Path
    format: str = "csv"
    delimiter: str = ","
    encoding: str = "utf-8"


@dataclass(frozen=True)
class ProtocolReference:
    """Reference to the protocol configuration used by an experiment."""

    config: Path


@dataclass(frozen=True)
class DataFile:
    """A data file associated with an experimental session."""

    file_id: str
    path: Path
    role: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolve(self, data_root: Path) -> Path:
        """Resolve this file path relative to the configured data root."""
        return (data_root / self.path).resolve()


@dataclass(frozen=True)
class Session:
    """One recording or behavioral session for an animal."""

    session_id: str
    session_number: int
    files: tuple[DataFile, ...]
    date: date | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Animal:
    """An animal enrolled in one experiment."""

    animal_id: str
    sessions: tuple[Session, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    group: str | None = None  # experimental group, e.g. "control"; optional


@dataclass(frozen=True)
class Experiment:
    """An experiment, its protocol, and its enrolled animals."""

    experiment_id: str
    name: str
    protocol: ProtocolReference
    animals: tuple[Animal, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProjectManifest:
    """Validated in-memory representation of a project manifest."""

    schema_version: str
    project: ProjectInfo
    data: DataConfig
    experiments: tuple[Experiment, ...]
    manifest_path: Path

    @property
    def manifest_directory(self) -> Path:
        """Directory containing the manifest YAML file."""
        return self.manifest_path.parent

    @property
    def data_root(self) -> Path:
        """Absolute data root, resolved relative to the manifest directory."""
        return (self.manifest_directory / self.data.root).resolve()

    def protocol_path(self, experiment: Experiment) -> Path:
        """Absolute protocol path, resolved relative to the manifest directory."""
        return (self.manifest_directory / experiment.protocol.config).resolve()

    def iter_files(
        self,
    ) -> Iterator[tuple[Experiment, Animal, Session, DataFile]]:
        """Yield experiment, animal, session, and file records in manifest order."""
        for experiment in self.experiments:
            for animal in experiment.animals:
                for session in animal.sessions:
                    for data_file in session.files:
                        yield experiment, animal, session, data_file

    def missing_paths(self) -> list[Path]:
        """Return referenced protocol and data-file paths that do not exist."""
        missing: list[Path] = []

        for experiment in self.experiments:
            protocol = self.protocol_path(experiment)
            if not protocol.is_file():
                missing.append(protocol)

        for _, _, _, data_file in self.iter_files():
            path = data_file.resolve(self.data_root)
            if not path.is_file():
                missing.append(path)

        return missing

    def validate_paths(self) -> None:
        """Raise an error if any referenced protocol or data file is missing."""
        missing = self.missing_paths()
        if missing:
            details = "\n".join(f"  - {path}" for path in missing)
            raise ManifestValidationError(
                "The following referenced files do not exist:\n" + details
            )


def _parse_date(value: Any, location: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ManifestValidationError(
                f"{location} must use YYYY-MM-DD format."
            ) from exc
    raise ManifestValidationError(f"{location} must be a date or null.")


def _parse_file(raw: Any, location: str) -> DataFile:
    item = _mapping(raw, location)
    return DataFile(
        file_id=_string(item.get("file_id"), f"{location}.file_id"),
        path=_relative_path(item.get("path"), f"{location}.path"),
        role=_string(item.get("role"), f"{location}.role"),
        metadata=_metadata(item.get("metadata"), f"{location}.metadata"),
    )


def _parse_session(raw: Any, location: str) -> Session:
    item = _mapping(raw, location)

    number = item.get("session_number")
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise ManifestValidationError(
            f"{location}.session_number must be a positive integer."
        )

    files = tuple(
        _parse_file(value, f"{location}.files[{index}]")
        for index, value in enumerate(
            _non_empty_list(item.get("files"), f"{location}.files")
        )
    )

    return Session(
        session_id=_string(item.get("session_id"), f"{location}.session_id"),
        session_number=number,
        date=_parse_date(item.get("date"), f"{location}.date"),
        files=files,
        metadata=_metadata(item.get("metadata"), f"{location}.metadata"),
    )


def _parse_animal(raw: Any, location: str) -> Animal:
    item = _mapping(raw, location)

    sessions = tuple(
        _parse_session(value, f"{location}.sessions[{index}]")
        for index, value in enumerate(
            _non_empty_list(item.get("sessions"), f"{location}.sessions")
        )
    )

    _unique(
        [session.session_id for session in sessions],
        f"session IDs in {location}",
    )

    session_numbers = [session.session_number for session in sessions]
    if len(session_numbers) != len(set(session_numbers)):
        raise ManifestValidationError(
            f"Session numbers must be unique within {location}."
        )

    group = item.get("group")
    return Animal(
        animal_id=_string(item.get("animal_id"), f"{location}.animal_id"),
        sessions=sessions,
        metadata=_metadata(item.get("metadata"), f"{location}.metadata"),
        group=None if group is None else _string(str(group), f"{location}.group"),
    )


def _parse_experiment(raw: Any, location: str) -> Experiment:
    item = _mapping(raw, location)
    protocol_data = _mapping(item.get("protocol"), f"{location}.protocol")

    protocol = ProtocolReference(
        config=_relative_path(
            protocol_data.get("config"),
            f"{location}.protocol.config",
        )
    )

    animals = tuple(
        _parse_animal(value, f"{location}.animals[{index}]")
        for index, value in enumerate(
            _non_empty_list(item.get("animals"), f"{location}.animals")
        )
    )

    _unique(
        [animal.animal_id for animal in animals],
        f"animal IDs in {location}",
    )

    return Experiment(
        experiment_id=_string(item.get("experiment_id"), f"{location}.experiment_id"),
        name=_string(item.get("name"), f"{location}.name"),
        protocol=protocol,
        animals=animals,
        metadata=_metadata(item.get("metadata"), f"{location}.metadata"),
    )


def manifest_from_dict(
    data: Mapping[str, Any],
    manifest_path: str | Path,
) -> ProjectManifest:
    """Validate decoded YAML data and construct a ProjectManifest."""
    raw = _mapping(data, "manifest")

    raw_version = raw.get("schema_version")
    if isinstance(raw_version, (int, float)) and not isinstance(raw_version, bool):
        # Unquoted ``schema_version: 1.0`` is read by YAML as a number.
        raise ManifestValidationError(
            f"schema_version must be quoted, e.g. schema_version: "
            f'"{SCHEMA_VERSION}" (got the number {raw_version!r}).'
        )
    version = _string(raw_version, "schema_version")
    if version != SCHEMA_VERSION:
        raise ManifestValidationError(
            f"Unsupported schema_version {version!r}; "
            f"expected {SCHEMA_VERSION!r}."
        )

    project_data = _mapping(raw.get("project"), "project")
    description = project_data.get("description")
    if description is not None and not isinstance(description, str):
        raise ManifestValidationError(
            "project.description must be a string or null."
        )

    project = ProjectInfo(
        id=_string(project_data.get("id"), "project.id"),
        name=_string(project_data.get("name"), "project.name"),
        description=description,
    )

    data_data = _mapping(raw.get("data"), "data")
    defaults = _mapping(data_data.get("defaults", {}), "data.defaults")

    data_config = DataConfig(
        root=_relative_path(data_data.get("root"), "data.root"),
        format=_string(defaults.get("format", "csv"), "data.defaults.format"),
        delimiter=_delimiter(
            defaults.get("delimiter", ","),
            "data.defaults.delimiter",
        ),
        encoding=_string(
            defaults.get("encoding", "utf-8"),
            "data.defaults.encoding",
        ),
    )

    experiments = tuple(
        _parse_experiment(value, f"experiments[{index}]")
        for index, value in enumerate(
            _non_empty_list(raw.get("experiments"), "experiments")
        )
    )

    _unique(
        [experiment.experiment_id for experiment in experiments],
        "experiment IDs",
    )

    file_ids = [
        data_file.file_id
        for experiment in experiments
        for animal in experiment.animals
        for session in animal.sessions
        for data_file in session.files
    ]
    _unique(file_ids, "file IDs")

    return ProjectManifest(
        schema_version=version,
        project=project,
        data=data_config,
        experiments=experiments,
        manifest_path=Path(manifest_path).expanduser().resolve(),
    )


def load_manifest(
    path: str | Path,
    *,
    validate_paths: bool = False,
) -> ProjectManifest:
    """Load and validate a YAML manifest.

    Relative data roots and protocol paths are resolved from the manifest
    directory. Data-file paths are resolved from the configured data root.

    Set ``validate_paths=True`` to additionally require all referenced
    protocol and data files to exist.
    """
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ManifestError(f"Could not parse YAML manifest: {exc}") from exc

    manifest = manifest_from_dict(raw, manifest_path)

    if validate_paths:
        manifest.validate_paths()

    return manifest
