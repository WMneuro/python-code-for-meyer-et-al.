from pathlib import Path

import pytest
import yaml

from meyer_et_al.manifest import (
    ManifestValidationError,
    load_manifest,
    manifest_from_dict,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "manifest.example.yaml"


def example_dict() -> dict:
    with EXAMPLE.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def test_example_manifest_loads():
    manifest = load_manifest(EXAMPLE)
    assert manifest.schema_version == "1.0"
    assert [a.animal_id for a in manifest.experiments[0].animals] == ["R301", "R305"]
    assert [a.group for a in manifest.experiments[0].animals] == ["female", "male"]
    split_session = manifest.experiments[0].animals[1].sessions[0]
    assert len(split_session.files) == 2
    assert len(list(manifest.iter_files())) == 4


def test_tab_delimiter_is_allowed(tmp_path):
    data = example_dict()
    data["data"]["defaults"]["delimiter"] = "\t"
    manifest = manifest_from_dict(data, tmp_path / "manifest.yaml")
    assert manifest.data.delimiter == "\t"


def test_unquoted_schema_version_gives_clear_error(tmp_path):
    data = example_dict()
    data["schema_version"] = 1.0
    with pytest.raises(ManifestValidationError, match="must be quoted"):
        manifest_from_dict(data, tmp_path / "manifest.yaml")


def test_duplicate_file_ids_rejected(tmp_path):
    data = example_dict()
    files = data["experiments"][0]["animals"][1]["sessions"][0]["files"]
    files[1]["file_id"] = files[0]["file_id"]
    with pytest.raises(ManifestValidationError, match="Duplicate file IDs"):
        manifest_from_dict(data, tmp_path / "manifest.yaml")


def test_absolute_data_root_rejected(tmp_path):
    data = example_dict()
    data["data"]["root"] = str(tmp_path.resolve())
    with pytest.raises(ManifestValidationError, match="relative path"):
        manifest_from_dict(data, tmp_path / "manifest.yaml")


def test_missing_paths_reports_missing_protocol(tmp_path):
    manifest = manifest_from_dict(example_dict(), tmp_path / "manifest.yaml")
    missing = manifest.missing_paths()
    assert manifest.protocol_path(manifest.experiments[0]) in missing


PROJECT_MANIFEST = Path(__file__).resolve().parents[1] / "manifest.yaml"


def test_project_manifest_loads():
    # Data files are not in git, so this only checks the manifest's structure.
    manifest = load_manifest(PROJECT_MANIFEST)
    animals = manifest.experiments[0].animals
    assert [a.animal_id for a in animals] == [f"R30{i}" for i in range(1, 8)]
    assert all(len(a.sessions) == 16 for a in animals)
    assert len(list(manifest.iter_files())) == 115
    assert manifest.protocol_path(manifest.experiments[0]).is_file()
