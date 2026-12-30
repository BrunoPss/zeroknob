import numpy as np
import pandas as pd
import pytest

from zeroknob.config import load_config
from zeroknob.evaluate import axis_pairs, axis_scores
from zeroknob.gap import mean_shift
from zeroknob.prompts import minimal_pairs, prompts
from zeroknob.stats import bootstrap_ci, pair_scores, word_bootstrap_ci


def test_prompt_and_pair_counts():
    test = prompts("test")
    assert len(test) == 4 * 10 * 5  # axes × words × templates
    pairs = minimal_pairs(test)
    assert len(pairs) == 4 * 125
    for i, j in pairs:
        assert test[i].pole == "plus" and test[j].pole == "minus"
        assert (test[i].axis, test[i].template) == (test[j].axis, test[j].template)
    assert len(minimal_pairs(prompts("dev"))) == 4 * 20
    test2 = prompts("test2")  # the replication set has the size of TEST
    assert len(test2) == len(test) and len(minimal_pairs(test2)) == len(pairs)


def test_no_word_is_in_two_lists():
    # Every list of every axis and pole: a TEST2 word must be new to the study.
    words = [word for spec in load_config()["axes"].values() for pole in ("plus", "minus")
             for split in ("test", "dev", "test2") for word in spec[pole][split]]
    assert len(words) == len(set(words))


def test_article_before_vowels():
    texts = {p.text for p in prompts("test")}
    assert "an airy synth sound" in texts and "a bright synth sound" in texts


def test_template_subset():
    subset = prompts("test", templates=["a {} synth sound"])
    assert len(subset) == 40 and len(minimal_pairs(subset)) == 4 * 25


def test_pair_scores_ties_and_nan():
    d = np.array([[1.0, -1.0, 0.0, np.nan], [1.0, 1.0, 0.0, np.nan]])
    assert pair_scores(d).tolist() == [1.0, 0.5, 0.5, 0.0]


def test_bootstrap_ci_brackets_the_mean():
    x = np.random.default_rng(0).random(200)
    lo, hi = bootstrap_ci(x)
    assert lo < x.mean() < hi
    lo, hi = bootstrap_ci(x + 1, paired_with=x)
    assert lo == pytest.approx(1) and hi == pytest.approx(1)


def test_axis_pairs_are_the_minimal_pairs_by_axis():
    test = prompts("test")
    by_axis = axis_pairs(test)
    assert sum(len(plus) for plus, _ in by_axis.values()) == len(minimal_pairs(test))
    for axis, (plus, minus) in by_axis.items():
        assert all(test[i].axis == axis == test[j].axis for i, j in zip(plus, minus, strict=True))


def test_axis_scores_on_another_axis_metric():
    # One seed; brightness plus prompts have the higher centroid and every plus prompt has the
    # higher crest factor, which counts as wrong (its sign is -1).
    items = prompts("test")
    plus = np.array([p.pole == "plus" for p in items])
    bright_plus = plus & np.array([p.axis == "brightness" for p in items])
    rows = pd.DataFrame({"seed": 0, "prompt": range(len(items)), "centroid": bright_plus * 1.0,
                         "attack_time": 0.0, "duration": 0.0, "crest_factor": plus * 1.0})
    own = axis_scores(rows, items)
    on_centroid = axis_scores(rows, items, metric_of="brightness")
    on_crest = axis_scores(rows, items, metric_of="distortion")
    assert on_centroid["brightness"].tolist() == own["brightness"].tolist() == [1.0] * 125
    assert on_centroid["attack"].tolist() == [0.5] * 125  # other axes do not move the centroid
    assert on_crest["distortion"].tolist() == own["distortion"].tolist() == [0.0] * 125
    assert on_crest["brightness"].tolist() == [0.0] * 125


def test_word_bootstrap_is_wider_when_one_word_decides():
    # 5 plus × 5 minus words × 5 templates; every pair with the plus word "a" fails.
    plus, minus = np.meshgrid(list("abcde"), list("vwxyz"), indexing="ij")
    plus, minus = np.repeat(plus.ravel(), 5), np.repeat(minus.ravel(), 5)
    scores = np.where(plus == "a", 0.0, 1.0)
    lo, hi = word_bootstrap_ci(scores, plus, minus)
    pair_lo, pair_hi = bootstrap_ci(scores)
    assert lo < pair_lo < scores.mean() < pair_hi <= hi
    lo, hi = word_bootstrap_ci(scores + 1, plus, minus, paired_with=scores)
    assert lo == pytest.approx(1) and hi == pytest.approx(1)


def test_mean_shift_moves_the_centre_and_stays_on_the_sphere():
    rng = np.random.default_rng(0)
    text = rng.normal(size=(50, 8)) + 3
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    audio_mean = -text.mean(axis=0)
    shifted = mean_shift(text, text.mean(axis=0), audio_mean)
    assert np.allclose(np.linalg.norm(shifted, axis=1), 1)
    assert shifted.mean(axis=0) @ audio_mean > 0 > text.mean(axis=0) @ audio_mean
