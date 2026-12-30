"""Step 5b: learning curve. Would more training data change the results?

    ./zk curve laion

Trains plain decoders (one per seed) on nested subsets of the training split, the
learning_curve fractions in the config; 1.0 reuses the decoders of ./zk train. For each size it
reports the R² of each parameter on the test split's audio and the directional accuracy per axis
on DEV prompts (never TEST). Early stopping always uses the full validation split.

Writes data/models/<encoder>/curve/, results/curve_r2_<encoder>.csv (one row per fraction and
seed) and results/curve_dev_<encoder>.csv (one row per fraction and axis, with a 95 % CI).
"""

import argparse

import pandas as pd

from zeroknob import clap, synth
from zeroknob.config import DATA, ENCODERS, RESULTS, load_config
from zeroknob.data import load_dataset, nested_subset
from zeroknob.decoder import Mlp, r2_per_parameter, train_mlp
from zeroknob.evaluate import axis_scores, measure
from zeroknob.prompts import prompts
from zeroknob.stats import summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=ENCODERS)
    args = parser.parse_args()

    cfg = load_config()
    curve = cfg["learning_curve"]
    ds = load_dataset(args.encoder)
    train, val, test = ds["train"], ds["val"], ds["test"]
    dim, k = train.emb.shape[1], train.params.shape[1]
    models = DATA / "models" / args.encoder
    names = synth.parameter_names()
    items = prompts("dev")
    text_emb = clap.load_encoder(args.encoder).embed_text([p.text for p in items])

    r2_rows, dev_rows = [], []
    with synth.render_pool() as pool:
        for fraction in curve["fractions"]:
            rows = nested_subset(len(train.params), fraction, curve["subset_seed"])
            measured = []
            for seed in cfg["decoder"]["seeds"]:
                path = models / (f"plain_seed{seed}.pt" if fraction == 1 else
                                 f"curve/plain_{fraction}_seed{seed}.pt")
                if path.exists():
                    model = Mlp.load(path, dim, k)
                else:
                    model = train_mlp(train.emb[rows], train.params[rows], val.emb, val.params,
                                      seed)
                    model.save(path)
                r2 = r2_per_parameter(test.params, model.predict(test.emb))
                r2_rows.append({"fraction": fraction, "n_train": rows.size, "seed": seed,
                                **dict(zip(names, r2, strict=True)), "mean": r2.mean()})
                measured.append(measure(model.predict(text_emb), pool)
                                .assign(seed=seed, prompt=range(len(items))))
            scores = axis_scores(pd.concat(measured), items)
            for axis, s in scores.items():
                dev_rows.append({"fraction": fraction, "n_train": rows.size, "axis": axis,
                                 **summary(s)})
            r2_mean = pd.DataFrame(r2_rows[-len(cfg["decoder"]["seeds"]):])["mean"].mean()
            print(f"{fraction:>5} ({rows.size} sounds): test R² {r2_mean:.3f}, DEV "
                  + " ".join(f"{a} {s.mean():.2f}" for a, s in scores.items()), flush=True)

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(r2_rows).to_csv(RESULTS / f"curve_r2_{args.encoder}.csv", index=False)
    pd.DataFrame(dev_rows).to_csv(RESULTS / f"curve_dev_{args.encoder}.csv", index=False)
    print(f"wrote results/curve_r2_{args.encoder}.csv and results/curve_dev_{args.encoder}.csv")


if __name__ == "__main__":
    main()
