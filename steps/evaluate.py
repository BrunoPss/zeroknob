"""Step 8: zero-shot results on TEST prompts for one encoder (RQ1, RQ2, part of RQ3).

    ./zk evaluate laion
    ./zk evaluate laion --split test2    step 8b: the replication on the TEST2 words

Every method turns each TEST prompt into parameters; each is rendered and measured.

    G0     plain decoder, text embedding as it is                 (RQ1)
    G1     plain decoder, text embedding after mean shift         (RQ2)
    G3     noise-injection decoder, text as it is                 (RQ2)
    B0     random parameters                                      (chance)
    B1     mean training parameters for every prompt              (chance)
    B2     retrieval: kNN over training audio embeddings, text as it is
    B2-G1  retrieval with the mean-shifted text                   (RQ3)

Decoders and B0 run once per seed; B1 and B2 are deterministic (seed 0 only).
Writes results/evaluate_<encoder>.csv: one row per method, seed and prompt.

With --split test2 the prompts are built from the TEST2 words instead, a second set of words
fixed after the TEST results to check that they hold for other words. Everything else is the
same: the trained decoders, the methods, and the DEV prompts as the text centre of the mean
shift. Writes results/evaluate_<encoder>_test2.csv.
"""

import argparse

import numpy as np
import pandas as pd

from zeroknob import clap
from zeroknob.config import DATA, ENCODERS, RESULTS, load_config
from zeroknob.data import load_dataset
from zeroknob.decoder import Knn, MeanPredictor, Mlp
from zeroknob.evaluate import axis_scores, measure, prompt_rows
from zeroknob.gap import mean_shift
from zeroknob.prompts import prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=ENCODERS)
    parser.add_argument("--split", choices=("test", "test2"), default="test")
    args = parser.parse_args()

    cfg = load_config()
    sigma = cfg["noise_sigma"][args.encoder]
    if sigma is None:
        raise SystemExit(f"set noise_sigma.{args.encoder} first (./zk sigma {args.encoder})")
    ds = load_dataset(args.encoder)
    train = ds["train"]
    dim, k = train.emb.shape[1], train.params.shape[1]
    models = DATA / "models" / args.encoder
    seeds = cfg["decoder"]["seeds"]

    encoder = clap.load_encoder(args.encoder)
    items = prompts(args.split)
    text = encoder.embed_text([p.text for p in items])
    mean_text = encoder.embed_text([p.text for p in prompts("dev")]).mean(axis=0)
    shifted = mean_shift(text, mean_text, train.emb.mean(axis=0))
    del encoder

    runs = []  # (method, seed, parameters for every prompt)
    for seed in seeds:
        plain = Mlp.load(models / f"plain_seed{seed}.pt", dim, k)
        noise = Mlp.load(models / f"noise{sigma}_seed{seed}.pt", dim, k)
        runs += [("G0", seed, plain.predict(text)), ("G1", seed, plain.predict(shifted)),
                 ("G3", seed, noise.predict(text)),
                 ("B0", seed, np.random.default_rng(seed).random((len(items), k)))]
    knn = Knn(train.emb, train.params)
    runs += [("B1", 0, MeanPredictor(train.params).predict(text)),
             ("B2", 0, knn.predict(text)), ("B2-G1", 0, knn.predict(shifted))]

    all_params = np.concatenate([P for _, _, P in runs])
    measured = measure(all_params)
    table = pd.concat([
        prompt_rows(items, P, measured.iloc[i * len(items):(i + 1) * len(items)],
                    method=method, seed=seed)
        for i, (method, seed, P) in enumerate(runs)
    ])
    RESULTS.mkdir(exist_ok=True)
    suffix = "" if args.split == "test" else f"_{args.split}"
    table.to_csv(RESULTS / f"evaluate_{args.encoder}{suffix}.csv", index=False)

    print(f"directional accuracy, {args.encoder}, {args.split.upper()} (CIs in ./zk report):")
    for method, rows in table.groupby("method", sort=False):
        scores = axis_scores(rows, items)
        print(f"  {method:<6} " + "  ".join(f"{a} {s.mean():.2f}" for a, s in scores.items()))


if __name__ == "__main__":
    main()
