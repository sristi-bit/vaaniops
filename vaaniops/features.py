"""Vibration feature extraction (Slice 1, Day 3)."""
import numpy as np
from scipy.stats import kurtosis, skew


def extract_features(signal: np.ndarray) -> dict:
    """Return {"rms", "kurtosis", "crest_factor", "skewness"} for a 1-D signal.

    Handles edge cases: empty signal and constant/zero signal (avoids divide-by-zero).
    """
    x = np.asarray(signal, dtype=float).ravel()
    if x.size == 0:
        raise ValueError("signal must be non-empty")

    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    crest_factor = float(peak / rms) if rms > 0.0 else 0.0

    # Constant signal has zero variance -> scipy kurtosis/skew would return NaN
    if np.all(x == x[0]):
        kurt = 0.0
        sk = 0.0
    else:
        kurt = float(kurtosis(x))
        sk = float(skew(x))

    return {
        "rms": rms,
        "kurtosis": kurt,
        "crest_factor": crest_factor,
        "skewness": sk,
    }