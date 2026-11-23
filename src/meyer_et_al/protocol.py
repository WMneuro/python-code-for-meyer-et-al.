"""Load protocol settings (trial timing and scoring thresholds)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ProtocolError(ValueError):
    """Raised when a protocol file is missing values or has bad values."""


@dataclass(frozen=True)
class Timing:
    """Event times in ms from trial start (names follow EBCC_CSV.m)."""

    baseline_start_ms: float  # Trial1Start
    cs_onset_ms: float  # CS1onset
    startle_end_ms: float  # CS1alpha
    early_end_ms: float  # CS1early
    us_onset_ms: float  # US1onset
    us_offset_ms: float  # US1offset


@dataclass(frozen=True)
class Thresholds:
    """Amplitude thresholds, in the units of the recorded signal."""

    cr_above_baseline: float  # AbsThresh
    bad_trial: float  # Badcriterion
    pre_cs_blink: float  # Spontcriterion
    double_cr: float  # doubleCRcriterion


@dataclass(frozen=True)
class Protocol:
    timing: Timing
    thresholds: Thresholds
    max_trials: int | None = None  # trials after this number are excluded
    source: Path | None = None


def _number(section: dict[str, Any], key: str, where: str) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{where}.{key} must be a number.")
    return float(value)


def protocol_from_dict(raw: dict[str, Any], source: Path | None = None) -> Protocol:
    if not isinstance(raw, dict):
        raise ProtocolError("Protocol file must be a YAML mapping.")
    timing_raw = raw.get("timing")
    thresholds_raw = raw.get("thresholds")
    if not isinstance(timing_raw, dict) or not isinstance(thresholds_raw, dict):
        raise ProtocolError("Protocol file needs 'timing' and 'thresholds' sections.")

    timing = Timing(**{k: _number(timing_raw, k, "timing") for k in Timing.__dataclass_fields__})
    thresholds = Thresholds(
        **{k: _number(thresholds_raw, k, "thresholds") for k in Thresholds.__dataclass_fields__}
    )

    order = [
        timing.baseline_start_ms, timing.cs_onset_ms, timing.startle_end_ms,
        timing.early_end_ms, timing.us_onset_ms, timing.us_offset_ms,
    ]
    if order != sorted(order):
        raise ProtocolError(
            "timing values must be in order: baseline_start <= cs_onset <= "
            "startle_end <= early_end <= us_onset <= us_offset."
        )
    max_trials = (raw.get("session") or {}).get("max_trials")
    if max_trials is not None and (
        isinstance(max_trials, bool) or not isinstance(max_trials, int) or max_trials < 1
    ):
        raise ProtocolError("session.max_trials must be a positive integer or null.")

    return Protocol(
        timing=timing, thresholds=thresholds, max_trials=max_trials, source=source
    )


def load_protocol(path: str | Path) -> Protocol:
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    return protocol_from_dict(raw, source=path)
