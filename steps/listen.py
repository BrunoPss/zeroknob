"""Listening examples as WAV files, for checking by ear and for the paper's audio examples.

    ./zk listen synth     before rendering the dataset: each axis parameter at 0, 0.5 and 1
                          (the others at 0.5, or as the axis' check_with sets
                          them) and 10 random parameter vectors
    ./zk listen laion     after ./zk evaluate laion: every TEST word with the first template,
                          for each method (seed 0), plus B4 at its full budget if ./zk optimize
                          has run for this encoder

Renders are deterministic, so the WAVs are exactly the sounds that were measured.
Writes results/listen/<synth|encoder>/: the WAV files and index.csv (what each file is, with
its metric values).
"""

import argparse

import numpy as np
import pandas as pd
import soundfile as sf

from zeroknob import metrics, synth
from zeroknob.config import ENCODERS, RESULTS, load_config


def write_all(out, names: list[str], P: np.ndarray, index: pd.DataFrame) -> None:
    """Render each row of ``P`` to ``out/<name>.wav`` and save the index with the parameters
    and metrics of each file."""
    sr = load_config()["render"]["sample_rate"]
    P = np.clip(P, 0, 1)
    audio = synth.render_many(P)
    for name, x in zip(names, audio, strict=True):
        path = out / f"{name}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, x, sr, subtype="PCM_16")
    params = pd.DataFrame(P, columns=synth.parameter_names())
    measured = pd.DataFrame([metrics.compute(x, sr) for x in audio])
    index = pd.concat([index.reset_index(drop=True), params, measured], axis=1)
    index.insert(0, "file", [f"{name}.wav" for name in names])
    index.to_csv(out / "index.csv", index=False)
    print(f"wrote {len(names)} WAV files and index.csv to {out.relative_to(RESULTS.parent)}")


def synth_examples() -> None:
    cfg = load_config()
    params = synth.parameter_names()
    middle = np.full(len(params), 0.5)
    names, P, rows = [], [], []
    for axis, spec in cfg["axes"].items():
        for param in spec["params"]:
            for value in (0.0, 0.5, 1.0):
                p = middle.copy()
                for other, v in spec.get("check_with", {}).get(param, {}).items():
                    p[params.index(other)] = v
                p[params.index(param)] = value
                names.append(f"{axis}_{param}_{value}")
                P.append(p)
                rows.append({"axis": axis, "param": param, "value": value})
    for i, p in enumerate(np.random.default_rng(0).random((10, len(params)))):
        names.append(f"random_{i:02d}")
        P.append(p)
        rows.append({"axis": "random"})
    write_all(RESULTS / "listen" / "synth", names, np.array(P), pd.DataFrame(rows))


def prompt_examples(encoder: str) -> None:
    cfg = load_config()
    path = RESULTS / f"evaluate_{encoder}.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing; run ./zk evaluate {encoder} first")
    df = pd.read_csv(path)
    df = df[(df.seed == 0) & (df.template == 0)]
    opt = cfg["optimize"]
    b4_path = RESULTS / "optimize.csv"
    if opt["encoder"] == encoder and b4_path.exists():
        b4 = pd.read_csv(b4_path)
        df = pd.concat([df, b4[b4.budget == b4.budget.max()].drop(columns="budget")])
    names = [f"{r.axis}/{r.method}_{r.pole}_{r.word.replace(' ', '-')}" for r in df.itertuples()]
    P = df[synth.parameter_names()].to_numpy()
    index = df[["method", "axis", "pole", "word", "text"]]
    write_all(RESULTS / "listen" / encoder, names, P, index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["synth", *ENCODERS])
    args = parser.parse_args()
    if args.what == "synth":
        synth_examples()
    else:
        prompt_examples(args.what)


if __name__ == "__main__":
    main()
