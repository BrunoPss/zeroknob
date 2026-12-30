"""Step 3: render the dataset.

Draws N parameter vectors uniformly from [0, 1]^K, renders one note per vector and marks
silent or clipping clips as invalid. Valid clips are split 80 / 10 / 10 into train / val / test.
Rendering goes shard by shard; run the step again to resume after an interruption.

Writes data/dataset/ (see zeroknob/data.py) and results/render.json.
"""

import argparse
import time

import numpy as np

from zeroknob import data, synth
from zeroknob.config import RESULTS, load_config, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None,
                        help="render processes (default: all CPUs)")
    args = parser.parse_args()

    cfg = load_config()["dataset"]
    k = len(synth.parameters())
    params_file = data.DATASET / "params.npy"
    if params_file.exists():
        params = np.load(params_file)
        if params.shape != (cfg["n"], k):
            raise SystemExit(f"{params_file} has shape {params.shape}, the config asks for "
                             f"({cfg['n']}, {k}); delete data/dataset to start again")
    else:
        rng = np.random.default_rng(cfg["sampling_seed"])
        params = rng.random((cfg["n"], k)).astype(np.float32)
        data.save_atomic(params_file, params)

    start = time.time()
    with synth.render_pool(args.workers) as pool:
        for i, (a, b) in enumerate(data.shards()):
            if data.shard_file(data.DATASET / "audio", i).exists():
                continue
            t = time.time()
            audio = synth.render_many(params[a:b], pool)
            valid = np.array([synth.is_valid(x) for x in audio])
            data.save_atomic(data.shard_file(data.DATASET / "valid", i), valid)
            data.save_atomic(data.shard_file(data.DATASET / "audio", i), data.to_int16(audio))
            print(f"shard {i}: rows {a}-{b}, {valid.mean():.1%} valid, {time.time() - t:.0f} s")

    valid = np.concatenate([np.load(data.shard_file(data.DATASET / "valid", i))
                            for i in range(len(data.shards()))])
    splits = data.make_splits(valid)
    np.savez(data.DATASET / "splits.npz", **splits)
    summary = {"n": int(valid.size), "valid": int(valid.sum()), "invalid": int((~valid).sum()),
               **{f"n_{name}": int(rows.size) for name, rows in splits.items()},
               "seconds_this_run": round(time.time() - start)}
    save_json(RESULTS / "render.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
