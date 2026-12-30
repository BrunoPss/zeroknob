"""Step 4: CLAP audio embeddings of every rendered clip, for one encoder.

    ./zk embed laion
    ./zk embed msclap

Goes shard by shard and resumes after an interruption. Writes data/embeddings/<encoder>/.
"""

import argparse
import time

import numpy as np

from zeroknob import clap, data
from zeroknob.config import DATA, ENCODERS, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=ENCODERS)
    args = parser.parse_args()

    sr = load_config()["render"]["sample_rate"]
    batch = load_config()["encoders"][args.encoder]["batch_size"]
    folder = DATA / "embeddings" / args.encoder
    encoder = None
    for i, (a, b) in enumerate(data.shards()):
        out = data.shard_file(folder, i)
        if out.exists():
            continue
        audio_file = data.shard_file(data.DATASET / "audio", i)
        if not audio_file.exists():
            raise SystemExit(f"{audio_file} missing; run ./zk render first")
        encoder = encoder or clap.load_encoder(args.encoder)
        t = time.time()
        audio = np.load(audio_file, mmap_mode="r")
        emb = np.concatenate([encoder.embed_audio(data.to_float(audio[j:j + batch]), sr)
                              for j in range(0, len(audio), batch)])
        data.save_atomic(out, emb)
        print(f"shard {i}: rows {a}-{b}, {time.time() - t:.0f} s")
    print(f"{args.encoder}: all {len(data.shards())} shards embedded in {folder}")


if __name__ == "__main__":
    main()
