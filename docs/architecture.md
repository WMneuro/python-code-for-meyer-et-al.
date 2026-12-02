# How the pipeline works

This package is a Python port of the CS-US analysis in the lab legacy MATLAB script
`EBCC_CSV_Amir4_05.m` (JTG 2009, edited by Amir 2014), plus new scripts for within-session figures.

## Data

Each CSV holds one recording session of one rat: a header, then one row per
trial with the trial number and 3968 samples covering 2000 ms. The signal is rectified, integrated EMG as recorded by the acquisition system, not raw EMG data in mV. A sample's time is
`k × 2000 / 3968` ms for sample `k` (1-based), as in MATLAB.

Trial timing (ms from trial start, `protocols/ebcc.yaml`): pre-CS baseline
200-500, CS onset 500, startle window 500-580, CR window 580-975, US 975-1040,
UR window from US offset for 100 ms.

## Steps

1. **Manifest** (`manifest.py`, `manifest_builder.py`). `manifest.yaml` lists every data file by animal and session, plus each animal's group. It is
   generated from the file names (`R301_Session1.csv`, `R305_Session1B.csv`) and `groups.csv`. See [manifest-format.md](manifest-format.md).

2. **Preprocessing** (`io/readers.py`, `preprocessing/`). Reads each session, joins split recordings (Session1 + Session1B) into one session, 
   and screens every trial: baseline mean and max, CR threshold (baseline mean + 0.5), bad trial and pre-CS blink (baseline max ≥ 0.5), 
   and past the 100-trial limit. Writes `<session>.npz` and `<session>_trials.csv`.

3. **Scoring** (`analysis/ebcc.py`). For each included trial: startle, CR (first crossing of the threshold in the CR window), 
   CR onset, peak time, amplitude, UR amplitude. Per session: % CRs, CR magnitude and amplitude, mean and SD of onset and peak, 
   UR amplitude, % startle, % early CRs, % pre-CS blinks, and the 15-bin CR onset histogram.

4. **Figures** (`visualization/`).
   - `psth`: mean ± SEM across animals for each session number, in 10 ms bins
     aligned to CS onset; raw, baseline-subtracted or z-scored against each animal's pooled pre-CS baseline; optionally one line per group.
   - `trials`: 3D waterfall of every trial in a session (or a group's
     trial-by-trial mean).
   - `view`: interactive trial-by-trial viewer with the scoring overlays from the MATLAB script's trial plot.

5. **Pynapple** (`io/pynapple_io.py`). Loads a preprocessed session as a `TsdFrame` (rows: time within the trial; columns: trials, with the trial
    table as column metadata), plus the scoring windows as an `IntervalSet`.

## Differences from the MATLAB script

Scoring matches MATLAB exactly (checked against MATLAB output for R301 Sessions 1 and 11; `tests/matlab_reference.py` is a line-by-line port kept as
a parity test), except for these deliberate changes:

- **% pre-CS blinks** is divided by the number of trials in the session, not by the length of the trial list (100).

- **Split sessions** (Session1 + Session1B) are joined into one session and trials after 100 are excluded.

- **No CS-alone trials.** The script's list of every 10th trial as CS-alone was wrong for this data; all trials are scored as CS-US.

- **NaN instead of 0** when there is nothing to average (e.g. CR onset in a session with no CRs).

Not ported, because this data doesn't use them: CS-alone scoring (including
double CRs), CS2 trials, US-alone trials and US intensity groups, and the
relative (baseline + SD) threshold.
