# Meyer et al. Python Codebase

Python codebase for organizing, processing, analyzing, and visualizing experimental data associated with Meyer et al.

The goal is to convert existing MATLAB analysis workflows into a modular Python package with a command-line interface (CLI). A manifest file is used to organize experimental datasets and specify file locations.

## Project Goals

- Convert existing lab MATLAB analysis scripts into Python.
- Provide a command-line interface for running analysis workflows.
- Generate analyses, figures, and results.

## Technologies

- **Python 3.12**
- **NumPy**
- **Pandas**
- **Matplotlib**
- **Pynapple**
- **PyYAML**

## Project Structure

```text
.
├── src/
│   ├── meyer_et_al/     # the Python package
│   ├── data/            # raw data (not tracked by git)
│   └── outputs/         # generated results (not tracked by git)
├── tests/               # pytest tests
├── examples/            # example manifest
├── docs/
├── pyproject.toml
└── uv.lock
```

*The project structure is under development.*

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for Python environment and dependency management.

Clone the repository and install the package and its dependencies:

```bash
git clone https://github.com/WMneuro/python-code-for-meyer-et-al.
cd python-code-for-meyer-et-al.
uv sync
```

## Usage

Create a manifest by scanning the data folder:

```bash
uv run meyer make-manifest src/data -o manifest.yaml
```

It groups files by animal and session using their names (for example
`R301_Session1.csv`, or `R305_Session1B.csv` for the second part of a session)
and lists any files it skipped. It won't replace an existing manifest unless you
add `--force`. For differently named files, pass `--pattern` with a regular
expression that has named groups `animal`, `session` and optionally `part`.
Run `uv run meyer make-manifest --help` for all options.

Check that a manifest is valid:

```bash
uv run meyer validate examples/manifest.example.yaml
```

Add `--check-files` to also confirm that every data file it lists exists.

## Tests

```bash
uv run pytest
```
