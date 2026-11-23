from dataclasses import dataclass
import numpy as np


@dataclass
class SessionData:
    trial_length: float
    n_bins: int
    bin_width_ms: float
    trial_numbers: np.ndarray
    data: np.ndarray