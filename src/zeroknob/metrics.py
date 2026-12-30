"""The four acoustic metrics, one per prompt axis. They never use CLAP.

- centroid      mean spectral centroid (Hz) over active frames            (brightness)
- attack_time   10 %→90 % rise time (s) of the RMS envelope               (attack)
- duration      time (s) the RMS envelope stays above -20 dB re its peak  (duration)
- crest_factor  20·log10(peak / RMS) (dB) over the active region          (distortion)

A frame is *active* when its RMS is within 40 dB of the loudest frame. The envelope uses a
1024-sample window (21 ms at 48 kHz), so attacks shorter than about 20 ms are not resolved.
A silent clip gives NaN.
"""

from __future__ import annotations

import librosa
import numpy as np

from zeroknob.config import load_config

NAMES = ("centroid", "attack_time", "duration", "crest_factor")


def compute(audio: np.ndarray, sr: int) -> dict[str, float]:
    """All four metrics for one mono clip."""
    m = load_config()["metrics"]
    x = np.asarray(audio, dtype=np.float32)
    nan = dict.fromkeys(NAMES, float("nan"))

    # Active STFT frames.
    rms = librosa.feature.rms(y=x, frame_length=m["n_fft"], hop_length=m["hop_length"])[0]
    if rms.max(initial=0.0) <= 0:
        return nan
    active = rms > rms.max() * 10 ** (m["active_threshold_db"] / 20)

    # Brightness: spectral centroid averaged over active frames.
    mag = np.abs(librosa.stft(x, n_fft=m["n_fft"], hop_length=m["hop_length"]))
    centroid = librosa.feature.spectral_centroid(S=mag, sr=sr, n_fft=m["n_fft"])[0]

    # Attack and duration from a finer RMS envelope.
    env = librosa.feature.rms(y=x, frame_length=m["envelope_frame"],
                              hop_length=m["envelope_hop"])[0]
    peak = env.max()
    rise = env[: int(np.argmax(env)) + 1]
    attack_frames = (_crossing(rise, m["attack_high"] * peak)
                     - _crossing(rise, m["attack_low"] * peak))
    above = env > peak * 10 ** (m["duration_threshold_db"] / 20)

    # Distortion: crest factor of the samples in active frames.
    hop = m["hop_length"]
    frame_of_sample = np.minimum((np.arange(x.size) + hop // 2) // hop, active.size - 1)
    y = x[active[frame_of_sample]].astype(np.float64)

    return {
        "centroid": float(centroid[active].mean()),
        "attack_time": float(attack_frames * m["envelope_hop"] / sr),
        "duration": float(above.sum() * m["envelope_hop"] / sr),
        "crest_factor": float(20 * np.log10(np.abs(y).max() / np.sqrt(np.mean(y**2)))),
    }


def _crossing(env: np.ndarray, level: float) -> float:
    """First (fractional) index where ``env`` reaches ``level``, linearly interpolated."""
    i = int(np.argmax(env >= level))
    if i == 0:
        return 0.0
    lo, hi = env[i - 1], env[i]
    return i - 1 + (level - lo) / (hi - lo)
