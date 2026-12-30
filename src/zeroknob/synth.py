"""Surge XT: the study patch, the parameter mapping and headless rendering with surgepy.

A parameter vector p ∈ [0, 1]^K is turned into Surge settings (``surge_values``), loaded on top
of the study patch in a fresh synth, and one note is rendered. A fresh synth per render makes
renders bit-identical; a reused synth carries state from one render to the next.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from zeroknob.config import ROOT, load_config

# The study patch: Osc 1 saw -> Filter 1 LP 24 dB -> waveshaper (Soft) -> amp EG. The other
# oscillators, noise and ring modulation are muted, the scene highpass is at its minimum
# (6.9 Hz), and FX, modulation, unison, drift and velocity sensitivity are off. Every
# oscillator retriggers, so renders repeat exactly. Values are in Surge's own units (enum index,
# semitones, dB, log2 seconds). The study parameters get mid-range values; renders set them.
PATCH_SETTINGS: dict[str, float] = {
    "A Osc 1 Type": 0, "A Osc 1 Shape": 0.0,                   # Classic, saw
    **{f"{sc} Osc {n} Retrigger": 1 for sc in "AB" for n in (1, 2, 3)},
    "A Osc 1 Unison Voices": 1,
    "A Osc Drift": 0.0, "A FM Routing": 0, "Character": 1,
    "A Osc 1 Volume": 1.0, "A Osc 1 Mute": 0, "A Osc 2 Mute": 1,
    "A Osc 3 Mute": 1, "A Ring Modulation 1x2 Mute": 1, "A Ring Modulation 2x3 Mute": 1,
    "A Noise Mute": 1,
    "A Highpass": -72.0,                                        # minimum, 6.9 Hz
    "A Filter Configuration": 0,                                # Serial 1
    "A Filter 1 Type": 2, "A Filter 1 Subtype": 0,              # LP 24 dB, Standard
    "A Filter 1 Cutoff": 12.0, "A Filter 1 Resonance": 0.3,     # 880 Hz
    "A Filter 1 FEG Mod Amount": 0.0, "A Filter 1 Keytrack": 0.0,
    "A Filter 2 Type": 0, "A Feedback": 0.0,
    "A Waveshaper Type": 1, "A Waveshaper Drive": 6.0,          # Soft, 6 dB
    "A Amp EG Attack": -5.0, "A Amp EG Decay": -2.0,            # 31 ms, 250 ms
    "A Amp EG Sustain": 0.1, "A Amp EG Release": -2.0,          # -20 dB, 250 ms
    "A Amp EG Envelope Mode": 0, "A Velocity > VCA Gain": 0.0,
    "A Play Mode": 0, "A Portamento": -8.0,                     # poly, no glide
    **{f"FX {chain}{slot} FX Type": 0 for chain in "ABSG" for slot in (1, 2, 3, 4)},
    "A Send FX 1 Level": 0.0, "A Send FX 2 Level": 0.0,
    "Scene Mode": 0, "Active Scene": 0,
}


@dataclass(frozen=True)
class Parameter:
    """One study parameter (a row of ``parameters`` in the config)."""

    name: str
    surge: str
    kind: str  # "param" (Surge's units) or "db" (dB, set as amplitude)
    lo: float
    hi: float
    setup: dict[str, float] = field(default_factory=dict)

    def value(self, p: float) -> float:
        return self.lo + float(p) * (self.hi - self.lo)


def parameters() -> list[Parameter]:
    return [Parameter(**p) for p in load_config()["parameters"]]


def parameter_names() -> list[str]:
    return [p.name for p in parameters()]


def surge_values(p: np.ndarray) -> dict[str, float]:
    """p ∈ [0, 1]^K → {Surge parameter name: value in Surge's units}."""
    params = parameters()
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (len(params),) or p.min() < 0 or p.max() > 1:
        raise ValueError(f"expected {len(params)} values in [0, 1], got {p}")
    values: dict[str, float] = {}
    for spec, x in zip(params, p, strict=True):
        values.update(spec.setup)
        v = spec.value(x)
        if spec.kind == "param":
            values[spec.surge] = v
        elif spec.kind == "db":
            values[spec.surge] = 10 ** (v / 20)
        else:
            raise ValueError(f"{spec.name}: unknown kind {spec.kind!r}")
    return values


def surge_handles(synth) -> dict[str, object]:
    """Parameter name → surgepy handle for every parameter of the synth's patch."""
    found: dict[str, object] = {}
    stack = [synth.getPatch()]
    while stack:  # iterative: a recursive closure would keep each synth alive longer
        node = stack.pop()
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
        elif hasattr(node, "getId"):
            found[synth.getParameterName(node.getId())] = node
    return found


def build_patch(path) -> None:
    """Write the study patch (``PATCH_SETTINGS`` on Surge's init patch) to ``path``.

    Run it in its own process: in surgepy 1.3.4, creating another synth after ``savePatch``
    in the same process can crash it later.
    """
    import surgepy

    s = surgepy.createSurge(load_config()["render"]["sample_rate"])
    handles = surge_handles(s)
    for name, value in PATCH_SETTINGS.items():
        s.setParamVal(handles[name], value)
    s.savePatch(str(path))


def study_synth(p: np.ndarray):
    """A fresh synth with the study patch loaded and parameter vector ``p`` set on top."""
    import surgepy

    cfg = load_config()["render"]
    s = surgepy.createSurge(cfg["sample_rate"])
    s.loadPatch(str(ROOT / cfg["patch"]))
    handles = surge_handles(s)
    for name, value in surge_values(p).items():
        s.setParamVal(handles[name], value)
    return s


def save_preset(p: np.ndarray, path) -> None:
    """Write the study patch with ``p`` set as an .fxp preset that Surge XT can open.

    Same caveat as ``build_patch``: run it in its own process.
    """
    study_synth(p).savePatch(str(path))


def render(p: np.ndarray) -> np.ndarray:
    """Render one note for parameter vector ``p`` → mono float32 audio."""
    cfg = load_config()["render"]
    sr = cfg["sample_rate"]
    s = study_synth(p)

    block = s.getBlockSize()
    n_samples = round(cfg["duration_s"] * sr)
    n_on = round(cfg["note_on_s"] * sr / block)
    n_total = math.ceil(n_samples / block)
    buf = s.createMultiBlock(n_total)
    s.playNote(0, cfg["midi_note"], cfg["velocity"], 0)
    s.processMultiBlock(buf, 0, n_on)
    s.releaseNote(0, cfg["midi_note"], 0)
    s.processMultiBlock(buf, n_on, n_total - n_on)
    return buf[:, :n_samples].mean(axis=0).astype(np.float32)


def render_pool(workers: int | None = None):
    """A process pool for ``render_many``. "spawn" so it is safe after CUDA has started."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def render_many(P: np.ndarray, pool=None) -> np.ndarray:
    """Render each row of ``P`` → (N, samples) float32, in ``pool`` (or a new one)."""
    if pool is None:
        with render_pool() as new_pool:
            return render_many(P, new_pool)
    chunk = max(1, len(P) // (4 * pool._max_workers))
    return np.stack(list(pool.map(render, P, chunksize=chunk)))


def is_valid(audio: np.ndarray) -> bool:
    """Discard rule: not silent (peak above -60 dBFS) and not clipping (peak below 0 dBFS)."""
    peak = float(np.max(np.abs(audio)))
    return 10 ** (load_config()["render"]["silent_peak_dbfs"] / 20) < peak < 1.0
