"""The two CLAP encoders behind one interface: ``embed_audio`` and ``embed_text``.

Both return L2-normalized float32 embeddings (LAION-CLAP: 512-d, MS-CLAP: 1024-d). Audio is
mono at any sample rate; each wrapper resamples to its model's rate. Checkpoints come from
the URLs in the config and are checked against their sha256 before use.
"""

from __future__ import annotations

import hashlib
import math
import urllib.request
from pathlib import Path

import numpy as np

from zeroknob.config import CACHE, load_config


def checkpoint(name: str) -> Path:
    """Download the encoder's checkpoint into cache/ once, then verify its sha256."""
    cfg = load_config()["encoders"][name]
    path = CACHE / "checkpoints" / cfg["url"].rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {cfg['url']}")
        urllib.request.urlretrieve(cfg["url"], path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    if digest.hexdigest() != cfg["sha256"]:
        raise RuntimeError(f"{path}: wrong sha256; delete the file to download it again")
    return path


def _l2(e) -> np.ndarray:
    e = np.asarray(e, dtype=np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


class LaionClap:
    sample_rate = 48000
    max_seconds = 10

    def __init__(self, device: str = "cuda"):
        import laion_clap

        cfg = load_config()["encoders"]["laion"]
        self.model = laion_clap.CLAP_Module(enable_fusion=False, amodel=cfg["amodel"],
                                            device=device)
        self.model.load_ckpt(str(checkpoint("laion")), verbose=False)

    def embed_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """(B, T) mono audio → (B, 512)."""
        import librosa
        import torch

        x = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        if sr != self.sample_rate:
            x = librosa.resample(x, orig_sr=sr, target_sr=self.sample_rate, axis=-1)
        x = np.ascontiguousarray(x[:, : self.max_seconds * self.sample_rate], dtype=np.float32)
        with torch.no_grad():
            return _l2(self.model.get_audio_embedding_from_data(x=x, use_tensor=False))

    def embed_text(self, texts: list[str]) -> np.ndarray:
        import torch

        texts = list(texts)
        batch = texts * 2 if len(texts) == 1 else texts  # the library fails on a single text
        with torch.no_grad():
            return _l2(self.model.get_text_embedding(batch, use_tensor=False)[: len(texts)])


class MsClap:
    sample_rate = 44100

    def __init__(self, device: str = "cuda"):
        from msclap import CLAP

        cfg = load_config()["encoders"]["msclap"]
        self.device = device
        self.model = CLAP(model_fp=str(checkpoint("msclap")), version=cfg["version"],
                          use_cuda=device.startswith("cuda"))
        self.max_seconds = int(self.model.args.duration)

    def embed_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """(B, T) mono audio → (B, 1024). Short clips are repeated to fill the model's window,
        as the library does for files."""
        import torch
        import torchaudio

        x = torch.from_numpy(np.atleast_2d(np.asarray(audio, dtype=np.float32)))
        if sr != self.sample_rate:
            x = torchaudio.transforms.Resample(sr, self.sample_rate)(x)
        n = self.max_seconds * self.sample_rate
        if x.shape[-1] < n:
            x = x.repeat(1, math.ceil(n / x.shape[-1]))
        x = x[:, :n].reshape(x.shape[0], 1, n).to(self.device)
        with torch.no_grad():
            return _l2(self.model._get_audio_embeddings(x).cpu().numpy())

    def embed_text(self, texts: list[str]) -> np.ndarray:
        import torch

        with torch.no_grad():
            return _l2(self.model.get_text_embeddings(list(texts)).cpu().numpy())


def load_encoder(name: str, device: str = "cuda"):
    return {"laion": LaionClap, "msclap": MsClap}[name](device)
