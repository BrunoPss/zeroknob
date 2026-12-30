"""From predicted parameters to directional accuracy: render, measure, compare pairs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from zeroknob import metrics, synth
from zeroknob.config import load_config
from zeroknob.prompts import Prompt, minimal_pairs
from zeroknob.stats import pair_scores


def measure(P: np.ndarray, pool=None) -> pd.DataFrame:
    """Render each parameter vector and compute the four metrics → one row per vector."""
    sr = load_config()["render"]["sample_rate"]
    audio = synth.render_many(np.clip(P, 0, 1), pool)
    return pd.DataFrame([metrics.compute(a, sr) for a in audio])


def prompt_rows(items: list[Prompt], P: np.ndarray, measured: pd.DataFrame, **columns):
    """One table row per prompt: the prompt, the predicted parameters, the metrics."""
    df = pd.DataFrame([vars(p) for p in items])
    df["prompt"] = range(len(items))
    for name, col in zip(synth.parameter_names(), np.asarray(P).T, strict=True):
        df[name] = col
    df = pd.concat([df, measured.reset_index(drop=True)], axis=1)
    for key, value in columns.items():
        df.insert(0, key, value)
    return df


def axis_pairs(items: list[Prompt]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{axis: (plus indices, minus indices)} into ``items``, in the order of axis_scores."""
    pairs = minimal_pairs(items)
    out = {}
    for axis in load_config()["axes"]:
        ax_pairs = [(i, j) for i, j in pairs if items[i].axis == axis]
        if ax_pairs:
            out[axis] = tuple(np.array(ax_pairs).T)
    return out


def axis_scores(rows: pd.DataFrame, items: list[Prompt],
                metric_of: str | None = None) -> dict[str, np.ndarray]:
    """{axis: per-pair scores} for the rows of one method (any number of seeds).

    ``rows`` has columns seed, prompt (index into ``items``) and the metrics.
    Each axis' pairs are scored on the axis' own metric. With ``metric_of``, the pairs of
    every axis are scored on the metric and sign of that axis instead: how much the prompts
    of one axis move the metric of another (the specificity table).
    """
    axes = load_config()["axes"]
    out = {}
    for axis, (plus, minus) in axis_pairs(items).items():
        spec = axes[metric_of or axis]
        deltas = []
        for _, seed_rows in rows.groupby("seed"):
            value = seed_rows.set_index("prompt")[spec["metric"]]
            deltas.append(spec["sign"] * (value.loc[plus].to_numpy()
                                          - value.loc[minus].to_numpy()))
        out[axis] = pair_scores(np.array(deltas))
    return out
