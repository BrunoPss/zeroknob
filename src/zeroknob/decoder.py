"""The decoder (CLAP embedding → synth parameters) and its two references.

- ``Mlp``: the decoder. Trained on audio embeddings only; with ``noise_sigma`` > 0, Gaussian
  noise is added to each training embedding, which is then renormalized (gap correction G3).
- ``MeanPredictor``: always predicts the mean training parameters (and is baseline B1).
- ``Knn``: the average parameters of the k nearest training embeddings (cosine). Given a text
  embedding instead of an audio one, this is the retrieval baseline B2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from zeroknob.config import load_config


def r2_per_parameter(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Coefficient of determination of each parameter (column)."""
    ss_res = ((true - pred) ** 2).sum(axis=0)
    ss_tot = ((true - true.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - ss_res / ss_tot


class Mlp(nn.Module):
    def __init__(self, dim: int, k: int):
        super().__init__()
        cfg = load_config()["decoder"]
        layers, width = [], dim
        for hidden in cfg["hidden"]:
            layers += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(cfg["dropout"])]
            width = hidden
        layers += [nn.Linear(width, k), nn.Sigmoid()]  # parameters live in [0, 1]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict(self, emb: np.ndarray) -> np.ndarray:
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            return self(torch.from_numpy(emb).to(device)).cpu().numpy()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: Path, dim: int, k: int, device: str = "cuda") -> Mlp:
        model = cls(dim, k).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        return model


def train_mlp(train_emb, train_params, val_emb, val_params, seed: int,
              noise_sigma: float = 0.0, device: str = "cuda", log=print) -> Mlp:
    """MSE + AdamW with early stopping on the validation loss; returns the best epoch's model."""
    cfg = load_config()["decoder"]
    torch.manual_seed(seed)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    model = Mlp(train_emb.shape[1], train_params.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    x, y = torch.from_numpy(train_emb).to(device), torch.from_numpy(train_params).to(device)
    xv, yv = torch.from_numpy(val_emb).to(device), torch.from_numpy(val_params).to(device)

    best, best_state, waited, epochs = float("inf"), None, 0, 0
    for epochs in range(1, cfg["max_epochs"] + 1):  # noqa: B007 (used in the log below)
        model.train()
        for idx in torch.randperm(len(x), generator=rng).split(cfg["batch_size"]):
            xb = x[idx]
            if noise_sigma > 0:
                xb = nn.functional.normalize(xb + noise_sigma * torch.randn_like(xb), dim=1)
            loss = nn.functional.mse_loss(model(xb), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = nn.functional.mse_loss(model(xv), yv).item()
        if val < best:
            best, waited = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg["patience"]:
                break
    log(f"  seed {seed} sigma {noise_sigma}: {epochs} epochs, best val MSE {best:.5f}")
    model.load_state_dict(best_state)
    return model


class MeanPredictor:
    def __init__(self, train_params: np.ndarray):
        self.mean = train_params.mean(axis=0)

    def predict(self, emb: np.ndarray) -> np.ndarray:
        return np.tile(self.mean, (len(emb), 1))


class Knn:
    def __init__(self, train_emb: np.ndarray, train_params: np.ndarray, k: int | None = None):
        self.emb, self.params = train_emb, train_params
        self.k = k or load_config()["knn_k"]

    def predict(self, emb: np.ndarray, batch: int = 1024) -> np.ndarray:
        out = []
        for a in range(0, len(emb), batch):
            sim = emb[a:a + batch] @ self.emb.T  # embeddings are unit length: cosine
            nearest = np.argpartition(-sim, self.k, axis=1)[:, : self.k]
            out.append(self.params[nearest].mean(axis=1))
        return np.concatenate(out)
