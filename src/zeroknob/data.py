"""The rendered dataset on disk and how the other steps load it.

    data/dataset/params.npy                 (N, K) float32, p ∈ [0, 1]
    data/dataset/audio/shard_XXX.npy        (shard, samples) int16, 16-bit like a WAV file
    data/dataset/valid/shard_XXX.npy        (shard,) bool, False = silent or clipping
    data/dataset/splits.npz                 train / val / test row numbers (valid rows only)
    data/embeddings/<encoder>/shard_XXX.npy (shard, dim) float32

Every row of every array is the same clip, so row i of the embeddings belongs to row i of the
parameters. Work is split into shards so an interrupted step resumes where it stopped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from zeroknob.config import DATA, load_config

DATASET = DATA / "dataset"


def shards() -> list[tuple[int, int]]:
    """(start, stop) row ranges of the shards."""
    cfg = load_config()["dataset"]
    return [(a, min(a + cfg["shard_size"], cfg["n"])) for a in range(0, cfg["n"],
                                                                     cfg["shard_size"])]


def shard_file(folder: Path, i: int) -> Path:
    return folder / f"shard_{i:03d}.npy"


def save_atomic(path: Path, array: np.ndarray) -> None:
    """Write to a temporary name first, so a half-written file never looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    tmp.rename(path)


def to_int16(audio: np.ndarray) -> np.ndarray:
    return np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16)


def to_float(audio: np.ndarray) -> np.ndarray:
    return audio.astype(np.float32) / 32767


def make_splits(valid: np.ndarray) -> dict[str, np.ndarray]:
    """Shuffle the valid rows with the split seed and cut them 80 / 10 / 10."""
    cfg = load_config()["dataset"]
    rows = np.flatnonzero(valid)
    rows = rows[np.random.default_rng(cfg["split_seed"]).permutation(rows.size)]
    n_train = round(cfg["split"]["train"] * rows.size)
    n_val = round(cfg["split"]["val"] * rows.size)
    return {"train": np.sort(rows[:n_train]),
            "val": np.sort(rows[n_train:n_train + n_val]),
            "test": np.sort(rows[n_train + n_val:])}


def nested_subset(n: int, fraction: float, seed: int) -> np.ndarray:
    """The first ``fraction`` of one fixed shuffle of ``range(n)``, sorted. With the same seed a
    smaller fraction's rows are always inside a larger one's."""
    order = np.random.default_rng(seed).permutation(n)
    return np.sort(order[: round(fraction * n)])


@dataclass
class Split:
    params: np.ndarray  # (n, K)
    emb: np.ndarray     # (n, dim)


def load_dataset(encoder: str) -> dict[str, Split]:
    """{"train", "val", "test"} → parameters and audio embeddings of that split."""
    params = np.load(DATASET / "params.npy")
    folder = DATA / "embeddings" / encoder
    missing = [i for i in range(len(shards())) if not shard_file(folder, i).exists()]
    if missing:
        raise FileNotFoundError(f"{folder}: shards {missing} missing; run ./zk embed {encoder}")
    emb = np.concatenate([np.load(shard_file(folder, i)) for i in range(len(shards()))])
    splits = np.load(DATASET / "splits.npz")
    return {name: Split(params[rows], emb[rows]) for name, rows in splits.items()}
