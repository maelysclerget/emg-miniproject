"""Simple trial-level EMG features."""

import numpy as np
import pandas as pd


FEATURE_NAMES = ["rms", "std", "waveform_length", "p95", "temporal_centroid"]


def extract_trial_features(emg, trials):
    """Extract five duration-independent features for each trial and channel."""
    emg = np.asarray(emg, dtype=float)
    rows = []

    for trial in trials.itertuples(index=False):
        segment = emg[trial.start : trial.stop]
        for channel in range(segment.shape[1]):
            signal = segment[:, channel]
            activation = np.clip(signal, 0, None)
            activation_sum = activation.sum()
            relative_time = np.linspace(0.0, 1.0, signal.size)
            rows.append(
                {
                    "movement": trial.movement,
                    "repetition": trial.repetition,
                    "split": trial.split,
                    "channel": channel + 1,
                    "rms": np.sqrt(np.mean(signal**2)),
                    "std": np.std(signal),
                    "waveform_length": np.mean(np.abs(np.diff(signal))),
                    "p95": np.percentile(signal, 95),
                    "temporal_centroid": (
                        np.sum(relative_time * activation) / activation_sum
                        if activation_sum > 0
                        else 0.5
                    ),
                }
            )

    return pd.DataFrame(rows)
