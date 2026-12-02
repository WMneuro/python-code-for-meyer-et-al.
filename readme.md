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

To record each animal's experimental group, make a CSV with columns
`animal_id` and `group`:

```
animal_id,group
R301,control
R302,treated
```

and pass it when building the manifest:

```bash
uv run meyer make-manifest src/data -o manifest.yaml --groups groups.csv --force
```

Every animal with data must be in the file (it stops and names any that are
missing). The group is written to each animal in the manifest (`group:`) and
appears as the `group` column of `session_scores.csv`. Keep the CSV and re-run
`make-manifest` rather than editing groups in the manifest by hand, since
rebuilding replaces the manifest.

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

Score CRs and URs for every session (run `preprocess` first):

```bash
uv run meyer score manifest.yaml
```

This ports the CS-US scoring of `EBCC_CSV.m`. For each included trial it finds
a startle, an early CR and a CR (signal reaching baseline mean + 0.5 in that
window), the CR onset, peak latency and amplitude, and the UR amplitude after
the US. Results go to `src/outputs/scores/` (change with `-o`; read preprocessed
files from another folder with `-i`):

- `<session_id>_trial_scores.csv`: one row per trial, with its category
  (1 = CR, 0 = no CR, -1 = rejected for a pre-CS blink) and scores
- `session_scores.csv`: one row per session with % CRs, CR magnitude and
  amplitude, CR onset and peak (mean and SD), UR amplitude, % early CRs,
  % startle, % pre-CS blinks and the 15-bin CR onset histogram, as in the
  script's `summary.tsv`

Differences from the script: % pre-CS blinks is divided by the number of trials
in the session, and values with nothing to average (such as CR onset in a
session with no CRs) are left empty instead of 0.

Plot EMG PSTHs grouped by session number (run `preprocess` first):

```bash
uv run meyer psth manifest.yaml
```

One panel per session number (all Session 1s, all Session 2s, ...). Each
animal's included trials are averaged, binned (10 ms bins aligned to CS onset),
and the panel shows the mean ± SEM across animals. The shaded area is the CS window (CS onset to US onset) and the dashed line
marks US onset. Writes `src/outputs/figures/psth_<experiment>.png` and `.svg`,
the plotted values as
`psth_<experiment>.csv`, and each animal's trace as `psth_<experiment>_animals.csv`.
Panels are labelled with bold letters (A, B, C, ...) in session order and the
figure has no overall title, so it can go straight into a paper; the `panel`
column of the CSV says which session each letter is. `--individual` figures use
the same letter as their panel in the grid.
Options: `--bin-ms 20`, `--baseline-subtract` (subtract each trial's pre-CS
baseline first), `--zscore` (z-score each animal's session against its pre-CS
baseline, pooled across the session's included trials), `--ymax 1.5` (zoom in
below the UR peak to see CRs), `--sessions 1 5 10` (plot only those session
numbers), `--individual` (also write one 5 × 4 in figure per session,
`psth_<experiment>_session<NN>.png` and `.svg`).

By group (needs groups in the manifest, see `make-manifest --groups`):
`--by-group` draws one line per group in every panel, mean ± SEM across that
group's animals, with a legend in the left-column panels. Groups keep the same
color everywhere (black, then red, then blue, ... in alphabetical order). It
writes `psth_<experiment>_by_group.png`, `.svg` and `.csv` (with a `group`
column), so the pooled figure is not overwritten. `--group control` plots only
the animals in the named group(s), with or without `--by-group`.

### Trial-by-trial 3D waterfall

Plot every trial of a session in 3D: time from CS onset across, trial number
receding into the page (trial 1 at the front), z-score up. It is meant for
seeing how responses change across a session, not for measurement:

```
uv run meyer trials manifest.yaml --sessions 11 --animals R301
```

Each trial is z-scored against the session's pooled pre-CS baseline (as in
`psth --zscore`) and binned at 10 ms. Each trial is a plain line with no fill underneath (add `--fill` to fill each
trace white so nearer trials hide the ones behind); excluded trials are red. Traces are clipped at `--zmax` (default: the 99th percentile of the
session's included trials); `--no-clip` draws every peak in full. `--elev` and `--azim` set the viewing angle
(default 35 and -60 degrees). Writes
`src/outputs/figures/trials/trials_<session_id>.png` and `.svg`. Other options:
`--sessions`, `--animals`, `--bin-ms`.

`--by-group` makes one waterfall per group and session number instead, where
each trial is the mean of that trial number across the group's animals (only
their included trials count), written as `trials_<group>_S<NN>.png`.
`--group control` limits either mode to the animals in the named group(s).

### Inspecting single trials

Step through one session's trials in a window, with the scoring overlays from
the MATLAB script's trial plot (nothing is saved):

```
uv run meyer view manifest.yaml R303_S10
uv run meyer view manifest.yaml R303_S10 --only cr --trial 40
```

The plot shows the raw trace (y axis 0-5, as in MATLAB), the CR threshold
(red, baseline mean + 0.5) across the CS-US interval, the bad-trial and pre-CS
blink criteria across the baseline window, CR onset and peak markers, and the
trial's scores and exclusion reasons. Keys: right/left or n/p for next and
previous, up/down for ±10, home/end for first and last; the Prev/Next
buttons step one trial. `--only` limits the trials to `included`, `cr`,
`no-cr`, `excluded`, `bad` or `pre-cs-blink`. Needs a desktop session (the
window uses matplotlib's default interactive backend).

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
