"""Step 7: measure the modality gap for one encoder (supports RQ2).

    ./zk gap laion

For each group of embeddings, the cosine similarity to its nearest training audio embedding:
held-out test audio (what the decoder is used to), TEST prompt texts as they are, and TEST
prompt texts after mean shift. If text sits far from the audio, the decoder is asked about
inputs it never saw in training. Also reports how far apart the two centres are.

Writes results/gap_<encoder>.csv (one row per embedding) and results/gap_<encoder>.json.
"""

import argparse

import numpy as np
import pandas as pd

from zeroknob import clap
from zeroknob.config import ENCODERS, RESULTS, save_json
from zeroknob.data import load_dataset
from zeroknob.gap import mean_shift, nearest_similarity, normalize
from zeroknob.prompts import prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=ENCODERS)
    args = parser.parse_args()

    ds = load_dataset(args.encoder)
    encoder = clap.load_encoder(args.encoder)
    mean_text = encoder.embed_text([p.text for p in prompts("dev")]).mean(axis=0)
    mean_audio = ds["train"].emb.mean(axis=0)
    text = encoder.embed_text([p.text for p in prompts("test")])

    groups = {
        "test audio": ds["test"].emb,
        "text": text,
        "text, mean shift": mean_shift(text, mean_text, mean_audio),
    }
    df = pd.concat([pd.DataFrame({"group": name,
                                  "nearest_similarity": nearest_similarity(e, ds["train"].emb)})
                    for name, e in groups.items()])
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"gap_{args.encoder}.csv", index=False)

    summary = {
        "centre_cosine": float(normalize(mean_text) @ normalize(mean_audio)),
        "centre_distance": float(np.linalg.norm(mean_text - mean_audio)),
        "median_nearest_similarity": df.groupby("group").nearest_similarity.median().to_dict(),
    }
    save_json(RESULTS / f"gap_{args.encoder}.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
