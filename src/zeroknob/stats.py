"""Directional accuracy and its bootstrap confidence interval.

For a minimal pair, delta = metric(plus render) - metric(minus render), multiplied by the
axis' sign. A pair scores 1 if delta > 0, 0.5 on a tie (a coin flip) and 0 otherwise,
including when a render is silent (NaN), so a method that ignores the prompt scores 50 %.
With several seeds, each pair's score is averaged
over seeds first; the CI then resamples pairs.

The pairs of an axis are every plus word × every minus word × every template, so many pairs share
a word and are not independent. The word bootstrap is a robustness check on the pair CI: it
resamples the descriptor words instead (a pair is counted once for each draw of its plus word
times each draw of its minus word), so it asks whether the result holds for other words like
these. It gives wider intervals.
"""

from __future__ import annotations

import numpy as np

from zeroknob.config import load_config


def pair_scores(deltas: np.ndarray) -> np.ndarray:
    """(seeds, pairs) signed deltas → (pairs,) scores in [0, 1], averaged over seeds."""
    d = np.atleast_2d(deltas)
    return np.where(d > 0, 1.0, np.where(d == 0, 0.5, 0.0)).mean(axis=0)


def bootstrap_ci(scores: np.ndarray, paired_with: np.ndarray | None = None) -> tuple:
    """95 % percentile CI of mean(scores), or of mean(scores - paired_with) for a difference."""
    cfg = load_config()["bootstrap"]
    x = scores if paired_with is None else scores - paired_with
    rng = np.random.default_rng(cfg["seed"])
    means = np.array([x[rng.integers(0, x.size, x.size)].mean()
                      for _ in range(cfg["resamples"])])
    tail = (1 - cfg["level"]) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def word_bootstrap_ci(scores: np.ndarray, plus_words, minus_words,
                      paired_with: np.ndarray | None = None) -> tuple:
    """Like bootstrap_ci, but resampling the plus and the minus words of the pairs."""
    cfg = load_config()["bootstrap"]
    x = scores if paired_with is None else scores - paired_with
    plus, plus_of_pair = np.unique(plus_words, return_inverse=True)
    minus, minus_of_pair = np.unique(minus_words, return_inverse=True)
    rng = np.random.default_rng(cfg["seed"])
    means = []
    for _ in range(cfg["resamples"]):
        plus_draws = np.bincount(rng.integers(0, plus.size, plus.size), minlength=plus.size)
        minus_draws = np.bincount(rng.integers(0, minus.size, minus.size), minlength=minus.size)
        means.append(np.average(x, weights=plus_draws[plus_of_pair] * minus_draws[minus_of_pair]))
    tail = (1 - cfg["level"]) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def summary(scores: np.ndarray) -> dict:
    lo, hi = bootstrap_ci(scores)
    return {"accuracy": float(scores.mean()), "ci_low": lo, "ci_high": hi,
            "n_pairs": int(scores.size)}
