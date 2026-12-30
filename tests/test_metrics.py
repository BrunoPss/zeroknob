import numpy as np
import pytest

from zeroknob.metrics import compute

SR = 48000
t = np.arange(4 * SR) / SR


def tone(freq, seconds=4.0):
    x = 0.5 * np.sin(2 * np.pi * freq * t)
    x[t >= seconds] = 0
    return x.astype(np.float32)


def test_higher_tone_has_higher_centroid():
    assert compute(tone(2000), SR)["centroid"] > compute(tone(500), SR)["centroid"]
    assert compute(tone(1000), SR)["centroid"] == pytest.approx(1000, rel=0.02)


def test_attack_time_of_a_linear_ramp():
    x = tone(440) * np.clip(t / 0.5, 0, 1)  # 0.5 s linear fade-in: 10 % → 90 % takes 0.4 s
    assert compute(x.astype(np.float32), SR)["attack_time"] == pytest.approx(0.4, abs=0.02)


def test_duration_of_a_one_second_tone():
    assert compute(tone(440, seconds=1.0), SR)["duration"] == pytest.approx(1.0, abs=0.03)


def test_crest_factor_sine_and_square():
    assert compute(tone(440), SR)["crest_factor"] == pytest.approx(3.01, abs=0.05)
    square = (0.5 * np.sign(np.sin(2 * np.pi * 440 * t))).astype(np.float32)
    assert compute(square, SR)["crest_factor"] < 0.5


def test_silence_gives_nan():
    assert all(np.isnan(v) for v in compute(np.zeros(SR, np.float32), SR).values())
