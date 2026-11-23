from pathlib import Path

import pytest

from meyer_et_al.cli import main
from meyer_et_al.manifest import ManifestError, load_manifest
from meyer_et_al.manifest_builder import scan_data_folder, write_manifest


def make_files(folder: Path, names: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text("")


@pytest.fixture
def project(tmp_path):
    make_files(
        tmp_path / "data",
        [
            "R301_Session1.csv",
            "R301_Session2.csv",
            "R301_Session10.csv",
            "R305_Session1.csv",
            "R305_Session1B.csv",
            "notes.csv",
        ],
    )
    make_files(tmp_path / "protocols", ["ebcc.yaml"])
    return tmp_path


def test_scan_parses_names_and_skips_others(project):
    result = scan_data_folder(project / "data")
    assert {(f.animal, f.session, f.part) for f in result.files} == {
        ("R301", 1, ""), ("R301", 2, ""), ("R301", 10, ""),
        ("R305", 1, ""), ("R305", 1, "B"),
    }
    assert result.skipped == [Path("notes.csv")]


def test_written_manifest_loads_and_finds_every_file(project):
    out = project / "manifest.yaml"
    write_manifest(out, project / "data")

    manifest = load_manifest(out, validate_paths=True)
    r301, r305 = manifest.experiments[0].animals
    assert [s.session_number for s in r301.sessions] == [1, 2, 10]
    split = r305.sessions[0]
    assert [f.path.name for f in split.files] == ["R305_Session1.csv", "R305_Session1B.csv"]
    assert [f.metadata["part"] for f in split.files] == ["A", "B"]
    assert "part" not in r301.sessions[0].files[0].metadata


def test_refuses_to_overwrite_without_force(project):
    out = project / "manifest.yaml"
    out.write_text("keep me")
    with pytest.raises(ManifestError, match="already exists"):
        write_manifest(out, project / "data")
    assert out.read_text() == "keep me"
    write_manifest(out, project / "data", overwrite=True)
    assert out.read_text() != "keep me"


def test_ambiguous_files_rejected(tmp_path):
    make_files(tmp_path / "data", ["R301_Session1.csv", "R301_Session01.csv"])
    with pytest.raises(ManifestError, match="cannot be told apart"):
        write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")


def test_custom_pattern(tmp_path):
    make_files(tmp_path / "data", ["mouseA-day3.csv", "mouseA-day4.csv"])
    out = tmp_path / "manifest.yaml"
    write_manifest(
        out, tmp_path / "data", pattern=r"^(?P<animal>mouse\w)-day(?P<session>\d+)$"
    )
    manifest = load_manifest(out)
    assert [s.session_number for s in manifest.experiments[0].animals[0].sessions] == [3, 4]


def test_cli_make_manifest(project, capsys):
    out = project / "manifest.yaml"
    assert main(["make-manifest", str(project / "data"), "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "2 animal(s), 4 session(s), 5 file(s)" in printed
    assert "notes.csv" in printed
    assert main(["validate", str(out), "--check-files"]) == 0
