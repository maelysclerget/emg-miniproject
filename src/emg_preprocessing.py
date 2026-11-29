"""Loading and preprocessing helpers for NinaPro DB1 EMG data."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt


def load_db1_exercise(file_path):
    """Load the variables needed from one NinaPro DB1 exercise file."""
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"NinaPro file not found: {file_path}")

    mat = loadmat(file_path, squeeze_me=True)
    required = ("emg", "restimulus", "rerepetition")
    missing = [name for name in required if name not in mat]
    if missing:
        raise KeyError(f"Missing required variables: {missing}")

    emg = np.asarray(mat["emg"], dtype=float)
    restimulus = np.asarray(mat["restimulus"], dtype=int).ravel()
    rerepetition = np.asarray(mat["rerepetition"], dtype=int).ravel()

    if emg.ndim != 2:
        raise ValueError(f"Expected a 2-D EMG array, got shape {emg.shape}")
    if not (emg.shape[0] == restimulus.size == rerepetition.size):
        raise ValueError("EMG and corrected label arrays have different lengths")

    return {
        "emg": emg,
        "restimulus": restimulus,
        "rerepetition": rerepetition,
        "subject": int(np.asarray(mat.get("subject", -1)).squeeze()),
        "exercise": int(np.asarray(mat.get("exercise", -1)).squeeze()),
        "variables": {
            name: {"shape": np.asarray(value).shape, "dtype": str(np.asarray(value).dtype)}
            for name, value in mat.items()
            if not name.startswith("__")
        },
    }


def find_active_trials(restimulus, rerepetition, sampling_rate=100.0):
    """Return one row per contiguous non-rest segment using corrected labels."""
    restimulus = np.asarray(restimulus)
    rerepetition = np.asarray(rerepetition)
    active = restimulus > 0
    label_change = (restimulus[1:] != restimulus[:-1]) | (
        rerepetition[1:] != rerepetition[:-1]
    )
    starts = np.flatnonzero(active & np.r_[True, label_change])
    stops = np.flatnonzero(active & np.r_[label_change, True]) + 1

    rows = []
    for start, stop in zip(starts, stops):
        movement = np.unique(restimulus[start:stop])
        repetition = np.unique(rerepetition[start:stop])
        if movement.size != 1 or repetition.size != 1:
            raise ValueError(f"Inconsistent corrected labels in samples {start}:{stop}")
        rows.append(
            {
                "movement": int(movement[0]),
                "repetition": int(repetition[0]),
                "start": int(start),
                "stop": int(stop),
                "n_samples": int(stop - start),
                "duration_s": (stop - start) / sampling_rate,
            }
        )
    return pd.DataFrame(rows)


def lowpass_emg(emg, sampling_rate=100.0, cutoff=1.0, order=1):
    """Apply an offline zero-phase Butterworth low-pass filter to each channel."""
    emg = np.asarray(emg, dtype=float)
    if emg.ndim != 2:
        raise ValueError("EMG must have shape (samples, channels)")
    if not 0 < cutoff < sampling_rate / 2:
        raise ValueError("Cutoff must be between 0 and the Nyquist frequency")

    sos = butter(order, cutoff, btype="lowpass", fs=sampling_rate, output="sos")
    return sosfiltfilt(sos, emg, axis=0)
