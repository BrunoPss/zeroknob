"""Step 6: choose the noise level of noise injection (G3) on DEV prompts only.

    ./zk sigma laion

For each candidate sigma (and 0 = the plain decoder), trains a seed-0 decoder, runs the DEV
prompts through it and reports directional accuracy per axis. Copy the best sigma into
noise_sigma in configs/study.yaml, then run ./zk train <encoder> again.

Writes results/sigma_<encoder>.csv.
"""

import argparse

import pandas as pd

from zeroknob import clap
from zeroknob.config import DATA, ENCODERS, RESULTS, load_config
from zeroknob.data import load_dataset
from zeroknob.decoder import Mlp, train_mlp
from zeroknob.evaluate import axis_scores, measure
from zeroknob.prompts import prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=ENCODERS)
    args = parser.parse_args()

    cfg = load_config()
    ds = load_dataset(args.encoder)
    train, val = ds["train"], ds["val"]
    dim, k = train.emb.shape[1], train.params.shape[1]
    items = prompts("dev")
    text_emb = clap.load_encoder(args.encoder).embed_text([p.text for p in items])

    rows = []
    for sigma in [0.0, *cfg["noise_sigma_candidates"]]:
        path = DATA / "models" / args.encoder / (f"noise{sigma}_seed0.pt" if sigma else
                                                 "plain_seed0.pt")
        if path.exists():
            model = Mlp.load(path, dim, k)
        else:
            model = train_mlp(train.emb, train.params, val.emb, val.params, 0, sigma)
            model.save(path)
        measured = measure(model.predict(text_emb)).assign(seed=0, prompt=range(len(items)))
        scores = {axis: s.mean() for axis, s in axis_scores(measured, items).items()}
        rows.append({"sigma": sigma, **scores, "mean": sum(scores.values()) / len(scores)})
        print(f"sigma {sigma}: " + " ".join(f"{a} {v:.2f}" for a, v in rows[-1].items()
                                            if a != "sigma"))

    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"sigma_{args.encoder}.csv", index=False)
    best = table.loc[table["mean"].idxmax(), "sigma"]
    print(f"\nbest on DEV: sigma = {best}. Set noise_sigma.{args.encoder}: {best} in "
          "configs/study.yaml (if it is 0, noise injection does not help on DEV; pick the best "
          "nonzero value so G3 is still reported).")


if __name__ == "__main__":
    main()
