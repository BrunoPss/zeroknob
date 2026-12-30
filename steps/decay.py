"""Step 5c: why the decay time has the lowest R² of the seven parameters.

    ./zk decay laion

The decay stage of the envelope falls from full level to the sustain level. When the sustain
level is high there is almost nothing to fall, so the decay time changes the sound very little
and cannot be recovered from it. This step checks that explanation on the test split's audio:
it cuts the sustain range into four equal parts and reports, for the sounds of each part, the
R² of the decay time and the share of the decay time's squared error. Both are means over the
plain decoders of ./zk train.

Writes results/decay_by_sustain_<encoder>.csv.
"""

import argparse

import numpy as np
import pandas as pd

from zeroknob.config import DATA, ENCODERS, RESULTS, load_config
from zeroknob.data import load_dataset
from zeroknob.decoder import Mlp, r2_per_parameter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=ENCODERS)
    args = parser.parse_args()

    cfg = load_config()
    names = [p["name"] for p in cfg["parameters"]]
    decay, sustain = names.index("amp_decay"), names.index("amp_sustain")
    lo, hi = cfg["parameters"][sustain]["lo"], cfg["parameters"][sustain]["hi"]  # dB

    test = load_dataset(args.encoder)["test"]
    dim, k = test.emb.shape[1], test.params.shape[1]
    models = DATA / "models" / args.encoder
    predictions = [Mlp.load(models / f"plain_seed{s}.pt", dim, k).predict(test.emb)
                   for s in cfg["decoder"]["seeds"]]

    true_decay = test.params[:, [decay]]
    total_error = [((true_decay - p[:, [decay]]) ** 2).sum() for p in predictions]
    edges = np.linspace(0, 1, 5)  # the scaled sustain level p, in four equal parts
    rows = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        part = (test.params[:, sustain] >= a) & (test.params[:, sustain] < b if b < 1 else True)
        r2 = [r2_per_parameter(true_decay[part], p[part][:, [decay]])[0] for p in predictions]
        share = [((true_decay[part] - p[part][:, [decay]]) ** 2).sum() / total
                 for p, total in zip(predictions, total_error, strict=True)]
        rows.append({"sustain_from_db": lo + a * (hi - lo), "sustain_to_db": lo + b * (hi - lo),
                     "n": int(part.sum()), "decay_r2": np.mean(r2),
                     "share_of_squared_error": np.mean(share)})
    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"decay_by_sustain_{args.encoder}.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
