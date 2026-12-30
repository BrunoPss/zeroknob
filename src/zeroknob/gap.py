"""Modality gap: how far text embeddings sit from audio embeddings, and mean shift (G1).

CLAP's text and audio embeddings occupy different regions of the shared space. Mean shift moves
a text embedding by the difference between the two regions' centres and puts it back on the
unit sphere: e' = normalize(e - mean_text + mean_audio). mean_text comes from the DEV prompts,
mean_audio from the training audio, so TEST prompts are never used.
"""

from __future__ import annotations

import numpy as np


def normalize(e: np.ndarray) -> np.ndarray:
    return e / np.linalg.norm(e, axis=-1, keepdims=True)


def mean_shift(text_emb: np.ndarray, mean_text: np.ndarray, mean_audio: np.ndarray) -> np.ndarray:
    return normalize(text_emb - mean_text + mean_audio).astype(np.float32)


def nearest_similarity(queries: np.ndarray, reference: np.ndarray, batch: int = 1024) -> np.ndarray:
    """Cosine similarity of each query to its nearest reference embedding."""
    return np.concatenate([(queries[a:a + batch] @ reference.T).max(axis=1)
                           for a in range(0, len(queries), batch)])
