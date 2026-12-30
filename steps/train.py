"""Step 5: train the decoders for one encoder and check them on held-out audio.

    ./zk train laion

Trains one plain decoder per seed and, once noise_sigma is set in the config (step 6, sigma),
one noise-injection decoder (G3) per seed. Models already on disk are kept, so run it again
after setting noise_sigma. The check compares, on the test split's audio embeddings, the R² of
each parameter for the MLP (mean over seeds), the kNN reference and the mean predictor.

Writes data/models/<encoder>/{plain,noise<sigma>}_seed<seed>.pt and
results/decoder_r2_<encoder>.csv.
"""

import argparse

import numpy as np
import pandas as pd

from zeroknob import synth
from zeroknob.config import DATA, ENCODERS, RESULTS, load_config
from zeroknob.data import load_dataset
from zeroknob.decoder import Knn, MeanPredictor, Mlp, r2_per_parameter, train_mlp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=ENCODERS)
    args = parser.parse_args()

    cfg = load_config()
    ds = load_dataset(args.encoder)
    train, val, test = ds["train"], ds["val"], ds["test"]
    dim, k = train.emb.shape[1], train.params.shape[1]
    models = DATA / "models" / args.encoder
    sigma = cfg["noise_sigma"][args.encoder]

    variants = {"plain": 0.0}
    if sigma is None:
        print("noise_sigma is not set for this encoder: training plain decoders only")
    else:
        variants[f"noise{sigma}"] = sigma
    for variant, noise in variants.items():
        for seed in cfg["decoder"]["seeds"]:
            path = models / f"{variant}_seed{seed}.pt"
            if not path.exists():
                train_mlp(train.emb, train.params, val.emb, val.params, seed, noise).save(path)

    plain = [Mlp.load(models / f"plain_seed{s}.pt", dim, k) for s in cfg["decoder"]["seeds"]]
    mlp_r2 = np.mean([r2_per_parameter(test.params, m.predict(test.emb)) for m in plain], axis=0)
    table = pd.DataFrame({
        "parameter": synth.parameter_names(),
        "mlp": mlp_r2,
        "knn": r2_per_parameter(test.params, Knn(train.emb, train.params).predict(test.emb)),
        "mean": r2_per_parameter(test.params, MeanPredictor(train.params).predict(test.emb)),
    })
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"decoder_r2_{args.encoder}.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
