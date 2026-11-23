"""Read eyeblink conditioning CSV files.

Each file has a short header followed by one row per trial::

    R301_Session1.csv
    Experiment & Condition:

    Trial Length: ,2.000000,sec.
    Number of Bins: ,3968.000000
    Bin Width (msec): ,0.504000

    BEHAVIOR
    Trial
    1,0.102945,0.100194,...     <- trial number, then one value per bin
    2,...

This follows the reading logic of the MATLAB script EBCC_CSV.m.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TIME_UNITS_TO_MS = {
    "sec": 1000.0, "sec.": 1000.0, "secs": 1000.0, "secs.": 1000.0, "seconds": 1000.0,
    "msec": 1.0, "msec.": 1.0, "ms": 1.0, "ms.": 1.0, "milliseconds": 1.0,
}


class ReaderError(ValueError):
    """Raised when a data file does not have the expected layout."""


@dataclass(frozen=True)
class SessionData:
    """Trials from one data file.

    ``data`` has shape (n_trials, n_bins); row ``i`` belongs to trial
    ``trial_numbers[i]``.
    """

    trial_length_ms: float
    n_bins: int
    header_bin_width_ms: float | None
    trial_numbers: np.ndarray
    data: np.ndarray
    source: Path | None = None

    @property
    def bin_width_ms(self) -> float:
        """Bin width used for analysis: trial length / number of bins.

        This is what the MATLAB script uses (2000 / 3968 = 0.50403 ms). The
        header's rounded "Bin Width" value (0.504) is kept only for reference.
        """
        return self.trial_length_ms / self.n_bins

    @property
    def n_trials(self) -> int:
        return int(self.data.shape[0])

    def time_ms(self) -> np.ndarray:
        """Time of each bin in ms from trial start (bin 1 is at one bin width)."""
        return np.arange(1, self.n_bins + 1) * self.bin_width_ms


def _header_value(line: str) -> tuple[str, list[str]]:
    name, _, rest = line.partition(":")
    fields = [f.strip() for f in rest.split(",")]
    return name.strip().lower(), [f for f in fields if f]


def read_session_csv(path: str | Path, encoding: str = "utf-8") -> SessionData:
    """Read one eyeblink conditioning CSV file."""
    path = Path(path)
    lines = path.read_text(encoding=encoding).splitlines()

    trial_length_ms: float | None = None
    n_bins: int | None = None
    header_bin_width: float | None = None
    behavior_start: int | None = None

    for index, line in enumerate(lines):
        if line.strip().upper().startswith("BEHA"):
            behavior_start = index
            break
        if ":" not in line:
            continue
        name, fields = _header_value(line)
        try:
            if name == "trial length":
                value, units = float(fields[0]), fields[1].lower()
                if units not in _TIME_UNITS_TO_MS:
                    raise ReaderError(f"{path.name}: unknown trial length units {units!r}.")
                trial_length_ms = value * _TIME_UNITS_TO_MS[units]
            elif name == "number of bins":
                n_bins = int(round(float(fields[0])))
            elif name.startswith("bin width"):
                header_bin_width = float(fields[0])
        except (IndexError, ValueError) as exc:
            if isinstance(exc, ReaderError):
                raise
            raise ReaderError(f"{path.name}: could not read header line {line!r}.") from exc

    if trial_length_ms is None or n_bins is None:
        raise ReaderError(f"{path.name}: header is missing Trial Length or Number of Bins.")
    if behavior_start is None:
        raise ReaderError(f"{path.name}: no BEHAVIOR section found.")

    # As in the MATLAB script: skip the BEHAVIOR and "Trial" lines, then read
    # rows until a short or empty line.
    trial_numbers: list[int] = []
    rows: list[np.ndarray] = []
    for line_number, line in enumerate(lines[behavior_start + 2 :], start=behavior_start + 3):
        if len(line) <= 10:
            break
        values = np.array([float(v) for v in line.split(",") if v.strip()], dtype=float)
        if values.size != n_bins + 1:
            raise ReaderError(
                f"{path.name} line {line_number}: expected {n_bins} values after the "
                f"trial number, found {values.size - 1}."
            )
        trial_numbers.append(int(values[0]))
        rows.append(values[1:])

    if not rows:
        raise ReaderError(f"{path.name}: no trials found.")
    if len(set(trial_numbers)) != len(trial_numbers):
        raise ReaderError(f"{path.name}: duplicate trial numbers.")

    return SessionData(
        trial_length_ms=trial_length_ms,
        n_bins=n_bins,
        header_bin_width_ms=header_bin_width,
        trial_numbers=np.array(trial_numbers, dtype=int),
        data=np.vstack(rows),
        source=path,
    )
