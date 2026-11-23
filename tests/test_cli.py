from pathlib import Path

from meyer_et_al.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "manifest.example.yaml"


def test_validate_example(capsys):
    assert main(["validate", str(EXAMPLE)]) == 0
    assert "Manifest OK" in capsys.readouterr().out


def test_validate_missing_file(tmp_path, capsys):
    assert main(["validate", str(tmp_path / "nope.yaml")]) == 1
    assert "Invalid manifest" in capsys.readouterr().err
