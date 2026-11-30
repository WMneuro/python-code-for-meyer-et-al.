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

Preprocess every session in a manifest:

```bash
uv run meyer preprocess manifest.yaml
```

This reads each session's CSV files (a session recorded in parts, such as
Session1 + Session1B, is appended into one continuous session, and trials after
`session.max_trials` in the protocol, currently 100, are excluded), then screens every trial using the pre-CS baseline
window and thresholds in `protocols/ebcc.yaml`, which come from the MATLAB
script `EBCC_CSV.m`. Results go to `src/outputs/preprocessed/` (change with `-o`):

- `<session_id>.npz`: the trial data (trials x bins), bin times in ms, trial
  numbers and which trials are included
- `<session_id>_trials.csv`: one row per trial with its source file, baseline
  mean and max, CR threshold, and the pre-CS blink, bad-trial and
  over-trial-limit flags
- `preprocessing_summary.csv`: trial counts for every session

### Working with sessions in Pynapple

A preprocessed session can be loaded as Pynapple objects. The EMG is a
`TsdFrame` with time within the trial (seconds) as rows and one column per
trial. Each trial's row of the trial table is attached as metadata, and the
analysis windows from the MATLAB script are an `IntervalSet`:

```python
from meyer_et_al.io.pynapple_io import load_preprocessed
from meyer_et_al.protocol import load_protocol

protocol = load_protocol("protocols/ebcc.yaml")
session = load_preprocessed("src/outputs/preprocessed/R301_S01.npz", protocol)

emg = session.emg                      # TsdFrame: time x trials
good = emg[:, emg.included]            # only included trials
cr_window = good.restrict(session.epoch("cr"))   # bins in the CR window
session.epochs                          # baseline, startle, cr, ur
session.events["us_onset"]              # CS/US times as Ts
```

The data files only hold each trial's 2 s window, so the time axis is time
within a trial; there is no real time between trials.

## Tests

```bash
uv run pytest
```
