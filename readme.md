# Meyer et al. Eyeblink Conditioning Analysis

Python tools for screening, scoring, and visualizing eyelid EMG recordings during
delay eyeblink conditioning in rats (Meyer et al.). The package reproduces the
lab's legacy MATLAB analysis `EBCC_CSV_Amir4_05.m` and adds figures for following
learning across sessions and within a session.

The pipeline screens trials for pre-CS blinks and noisy baselines, scores
CRs and URs on every CS-US trial, summarizes each session (% CRs, CR amplitude, onset 
and peak latency, UR amplitude), plots session-by-session PSTHs by animal or experimental group, and
shows every trial of a session as a 3D waterfall. CR/UR scoring matches the
MATLAB script's output on the same data.

## Quickstart

### 1. Install Python

Install Python 3.12 from [python.org](https://www.python.org/downloads/). On
Windows, select **Add python.exe to PATH** on the installer's first screen. Open
a new PowerShell window and verify:

```powershell
python --version
```

It should report `Python 3.12.x`.

### 2. Save the repository locally

Clone the repository with GitHub Desktop or from the command line:

```powershell
git clone https://github.com/WMneuro/python-code-for-meyer-et-al.
```

Keep it in a folder that is not synchronized by OneDrive or Dropbox. Put the
recording CSVs in `src/data/`.

### 3. Install the package

From PowerShell in the repository root:

```powershell
python -m pip install uv
uv sync --frozen
uv run meyer --help
```

### 4. Describe the dataset

The manifest lists which recording files belong to which animal and session. It
is built by scanning the data folder:

```powershell
uv run meyer make-manifest src/data -o manifest.yaml --groups groups.csv
```

Files are matched by name, such as `R301_Session1.csv`, or
`R305_Session1B.csv` for the second file of a session recorded in two parts.
`groups.csv` assigns each animal to an experimental group and is optional:

```csv
animal_id,group
RXXX, group 1
RXXX, group 2
```

### 5. Run the analysis

```powershell
uv run meyer preprocess manifest.yaml
uv run meyer score manifest.yaml
uv run meyer psth manifest.yaml --zscore (without zcore, it will use arbitrary units)
```

This screens every trial, scores CRs and URs, and draws one PSTH panel per
session number. Results are written to `src/outputs/` (not tracked by git).

## What each step does

| Step | Command | What it does | Output |
| --- | --- | --- | --- |
| Describe data | `meyer make-manifest` | Lists every animal, session, and file; attaches groups | `manifest.yaml` |
| Check data | `meyer validate` | Checks the manifest; `--check-files` confirms every file exists | report |
| Screen trials | `meyer preprocess` | Joins split sessions, keeps the first 100 trials, flags pre-CS blinks and noisy baselines | `src/outputs/preprocessed/` |
| Score | `meyer score` | Per trial: CR, early CR, startle, CR onset, peak latency, amplitude, UR amplitude. Per session: the same summary as the MATLAB `summary.tsv` | `src/outputs/scores/` |
| Session PSTHs | `meyer psth` | Mean ± SEM EMG across animals, one panel per session number | `src/outputs/figures/` |
| Trial waterfall | `meyer trials` | Every trial of a session in 3D, to see CRs emerge across a session | `src/outputs/figures/trials/` |
| Inspect trials | `meyer view` | Steps through one session's trials with the scoring criteria drawn on | a window, nothing saved |

Every command takes `--help`. Trial timing (baseline 200–500 ms, CS at 500 ms,
US at 975–1040 ms) and scoring thresholds (CR = signal at least 0.5 above the baseline mean) 
are set in [`protocols/ebcc.yaml`](protocols/ebcc.yaml).

### Scoring

`session_scores.csv` has one row per session with % CRs, CR magnitude and
amplitude, CR onset and peak latency (mean and SD), UR amplitude, % early CRs,
% startle, % pre-CS blinks, and the CR onset histogram, plus each animal's group. 
`<session>_trial_scores.csv` has the same measures for every trial, with
its category (1 = CR, 0 = no CR, -1 = rejected for a pre-CS blink).

Two choices differ from the legacy MATLAB script: (1) %pre-CS blinks is divided by the
number of trials in the session rather than 100, (2) measures with nothing to average (such as CR onset in a session without CRs) 
are left empty instead of reported as 0.

### Figures

- **PSTHs.** Panels are labelled A, B, C, … with no overall title. The CSV saved beside each figure gives the plotted values and which
  session each letter is. `--zscore` expresses the EMG relative to each animal's pre-CS baseline, `--ymax` zooms in below the UR to show CRs, `--by-group`
  draws one line per group, `--group` keeps only the named group(s), 
  and `--individual` also saves each session as its own figure.

-**Trial waterfalls.** Trial 1 is in front and later trials recede, so CRs can be seen appearing as the animal learns. 
  Excluded trials are red. `--by-group` averages each trial number across a group's animals, `--fill` hides trials
  behind nearer ones, `--no-clip` shows UR peaks in full, and `--raw` plots the
  signal as recorded (0–5) instead of z-scored. `--cr-only` cuts the time axis to the
  protocol's CR window (80–475 ms after CS onset), leaving out the UR so the CRs set the height.

- **Trial viewer.** An interactive window for checking how individual trials
  were scored. Arrow keys or the Prev/Next buttons move between trials, and `--only` limits it to CR, no-CR, or excluded trials.


### Working in Python

Preprocessed sessions load as [Pynapple](https://pynapple.org) objects for
custom analyses:

```python
from meyer_et_al.io.pynapple_io import load_preprocessed
from meyer_et_al.protocol import load_protocol

session = load_preprocessed("src/outputs/preprocessed/R301_S01.npz",
                            load_protocol("protocols/ebcc.yaml"))
emg = session.emg                                 # time x trials
cr_window = emg[:, emg.included].restrict(session.epoch("cr"))
```

## Repository structure

```text
python-code-for-meyer-et-al./
├── src/
│   ├── meyer_et_al/        the analysis package and `meyer` command
│   ├── data/               raw recordings (ignored by git)
│   └── outputs/            generated results and figures (ignored by git)
├── protocols/ebcc.yaml     trial timing and scoring thresholds
├── manifest.yaml           which files belong to which animal and session
├── groups.csv              animal-to-group table (ignored by git)
├── examples/               example manifest with every field
├── docs/                   pipeline and manifest guides
├── tests/                  tests, including a line-by-line MATLAB port for parity
├── pyproject.toml          package and dependency configuration
└── uv.lock                 reproducible dependency lock
```

## Documentation

| Guide | Contents |
| --- | --- |
| [Pipeline](docs/architecture.md) | Each analysis step, how it maps to the MATLAB script, and the deliberate differences |
| [Manifest format](docs/manifest-format.md) | Manifest fields, the groups file, and file-name patterns |
| [Example manifest](examples/manifest.example.yaml) | A small manifest showing every field |

## Development

Run the tests with:

```powershell
uv run pytest
```

The scoring tests compare the package against a direct, loop-by-loop translation of the MATLAB script (`tests/matlab_reference.py`). GitHub Actions
runs the tests on every push. Analysis parameters live in `protocols/ebcc.yaml` and are choices carried over from the lab's MATLAB analysis, not fixed properties of the data.
