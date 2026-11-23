"""Preprocess the sessions listed in a manifest.

For each session this:

1. reads every file of the session (a session recorded in parts, like
   Session1 + Session1B, is appended in part order as if it were one
   continuous recording),
2. numbers the trials 1..N across the whole session, keeping each trial's
   original file and trial number,
3. screens trials using the protocol (see ``cleaning.py``), including
   excluding trials after the protocol's ``max_trials``,
4. saves the trial data and a trial table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from meyer_et_al.io.readers import ReaderError, read_session_csv
from meyer_et_al.manifest import Animal, Experiment, ProjectManifest, Session
from meyer_et_al.preprocessing.cleaning import screen_trials
from meyer_et_al.protocol import Protocol, load_protocol


@dataclass(frozen=True)
class PreprocessedSession:
    experiment_id: str
    animal_id: str
    session_id: str
    session_number: int
    bin_width_ms: float
    data: np.ndarray  # (n_trials, n_bins)
    trials: pd.DataFrame  # one row per trial, in the same order as data

    @property
    def time_ms(self) -> np.ndarray:
        return np.arange(1, self.data.shape[1] + 1) * self.bin_width_ms


def preprocess_session(
    manifest: ProjectManifest,
    experiment: Experiment,
    animal: Animal,
    session: Session,
    protocol: Protocol,
) -> PreprocessedSession:
    files = sorted(session.files, key=lambda f: str(f.metadata.get("part", "")))
    parts = [read_session_csv(f.resolve(manifest.data_root), manifest.data.encoding) for f in files]

    first = parts[0]
    for data_file, part in zip(files, parts):
        if part.n_bins != first.n_bins or part.trial_length_ms != first.trial_length_ms:
            raise ReaderError(
                f"{session.session_id}: {data_file.file_id} has a different trial "
                "length or number of bins from the session's other files."
            )

    data = np.vstack([p.data for p in parts])
    origin = pd.DataFrame(
        {
            "file_id": np.concatenate([[f.file_id] * p.n_trials for f, p in zip(files, parts)]),
            "part": np.concatenate(
                [[str(f.metadata.get("part", ""))] * p.n_trials for f, p in zip(files, parts)]
            ),
            "file_trial": np.concatenate([p.trial_numbers for p in parts]),
        }
    )

    trials = pd.concat(
        [
            pd.DataFrame(
                {
                    "experiment_id": experiment.experiment_id,
                    "animal_id": animal.animal_id,
                    "session_id": session.session_id,
                    "session_number": session.session_number,
                    "trial": np.arange(1, len(data) + 1),
                }
            ),
            origin,
            screen_trials(data, protocol, first.bin_width_ms),
        ],
        axis=1,
    )

    return PreprocessedSession(
        experiment_id=experiment.experiment_id,
        animal_id=animal.animal_id,
        session_id=session.session_id,
        session_number=session.session_number,
        bin_width_ms=first.bin_width_ms,
        data=data,
        trials=trials,
    )


def iter_preprocessed(manifest: ProjectManifest) -> Iterator[PreprocessedSession]:
    """Preprocess every session in the manifest, in manifest order."""
    for experiment in manifest.experiments:
        protocol = load_protocol(manifest.protocol_path(experiment))
        for animal in experiment.animals:
            for session in animal.sessions:
                yield preprocess_session(manifest, experiment, animal, session, protocol)


def save_session(result: PreprocessedSession, output_dir: Path) -> tuple[Path, Path]:
    """Save ``<session_id>.npz`` (trial data) and ``<session_id>_trials.csv``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / f"{result.session_id}.npz"
    csv_path = output_dir / f"{result.session_id}_trials.csv"
    np.savez_compressed(
        npz_path,
        data=result.data,
        time_ms=result.time_ms,
        trial=result.trials["trial"].to_numpy(),
        included=result.trials["included"].to_numpy(),
        bin_width_ms=result.bin_width_ms,
    )
    result.trials.to_csv(csv_path, index=False)
    return npz_path, csv_path


def session_summary(result: PreprocessedSession) -> dict[str, object]:
    trials = result.trials
    return {
        "experiment_id": result.experiment_id,
        "animal_id": result.animal_id,
        "session_id": result.session_id,
        "session_number": result.session_number,
        "n_files": trials["file_id"].nunique(),
        "n_trials": len(trials),
        "n_pre_cs_blink": int(trials["pre_cs_blink"].sum()),
        "n_bad": int(trials["bad_trial"].sum()),
        "n_over_trial_limit": int(trials["over_trial_limit"].sum()),
        "n_included": int(trials["included"].sum()),
    }


def preprocess_manifest(
    manifest: ProjectManifest, output_dir: str | Path
) -> pd.DataFrame:
    """Preprocess and save every session; returns and saves a summary table."""
    output_dir = Path(output_dir)
    rows = []
    for result in iter_preprocessed(manifest):
        save_session(result, output_dir)
        rows.append(session_summary(result))
    summary = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "preprocessing_summary.csv", index=False)
    return summary
