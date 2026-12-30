"""Step 9: CTAG-style optimization baseline B4 (RQ3), LAION-CLAP only.

For each prompt, CMA-ES searches the parameters directly: render a population, embed the
renders with CLAP, score each by cosine similarity to the prompt's text embedding, repeat until
the render budget is spent. The best parameters so far are kept at each checkpoint of the budget
(20, 50, ... renders), which gives the accuracy-vs-budget curve from one run.

Uses the TEST words with one template (see optimize in the config). Also times the decoder
(text embedding + one forward pass) and retrieval B2 (text embedding + kNN over the training
audio embeddings) on the same prompts for the speed comparison.

Writes results/optimize.csv (one row per prompt and checkpoint) and results/optimize.json
(median times per prompt and the machine that measured them: CPU, GPU, driver, versions).
"""

import time

import cma
import numpy as np
import pandas as pd

from zeroknob import clap, synth
from zeroknob.config import DATA, RESULTS, load_config, machine, save_json
from zeroknob.data import load_dataset
from zeroknob.decoder import Knn, Mlp
from zeroknob.evaluate import axis_scores, measure, prompt_rows
from zeroknob.prompts import prompts


def main() -> None:
    cfg = load_config()
    opt = cfg["optimize"]
    sr = cfg["render"]["sample_rate"]
    batch = cfg["encoders"][opt["encoder"]]["batch_size"]
    k = len(synth.parameters())
    encoder = clap.load_encoder(opt["encoder"])
    items = prompts("test", templates=[opt["template"]])
    text = encoder.embed_text([p.text for p in items])

    best_at = {c: [] for c in opt["checkpoints"]}  # checkpoint → best parameters per prompt
    seconds, clap_sim = [], {c: [] for c in opt["checkpoints"]}
    with synth.render_pool() as pool:
        for i, item in enumerate(items):
            start = time.time()
            es = cma.CMAEvolutionStrategy(np.full(k, 0.5), opt["sigma0"], {
                "bounds": [0, 1], "popsize": opt["popsize"], "seed": opt["seed"], "verbose": -9})
            best_x, best_sim, used = None, -np.inf, 0
            while used < opt["budget"]:
                X = es.ask()
                audio = synth.render_many(np.clip(X, 0, 1), pool)
                emb = np.concatenate([encoder.embed_audio(audio[j:j + batch], sr)
                                      for j in range(0, len(audio), batch)])
                sims = emb @ text[i]
                es.tell(X, list(-sims))  # CMA-ES minimizes
                used += len(X)
                if sims.max() > best_sim:
                    best_sim, best_x = float(sims.max()), np.clip(X[int(sims.argmax())], 0, 1)
                for c in opt["checkpoints"]:
                    if used >= c and len(best_at[c]) == i:
                        best_at[c].append(best_x)
                        clap_sim[c].append(best_sim)
            seconds.append(time.time() - start)
            print(f"{i + 1}/{len(items)} '{item.text}': similarity {best_sim:.3f}, "
                  f"{seconds[-1]:.0f} s")

        params = np.concatenate([np.array(best_at[c]) for c in opt["checkpoints"]])
        measured = measure(params, pool)

    n = len(items)
    table = pd.concat([
        prompt_rows(items, best_at[c], measured.iloc[j * n:(j + 1) * n], method="B4", seed=0,
                    budget=c).assign(clap_similarity=clap_sim[c])
        for j, c in enumerate(opt["checkpoints"])
    ])
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "optimize.csv", index=False)

    # Decoder and B2 speed on the same prompts, one prompt at a time: text embedding + one
    # forward pass (decoder) or + the k nearest training audio embeddings (B2).
    model = Mlp.load(DATA / "models" / opt["encoder"] / "plain_seed0.pt", text.shape[1], k)
    train = load_dataset(opt["encoder"])["train"]
    knn = Knn(train.emb, train.params)
    decoder_seconds, b2_seconds = [], []
    for item in items:
        start = time.time()
        model.predict(encoder.embed_text([item.text]))
        decoder_seconds.append(time.time() - start)
        start = time.time()
        knn.predict(encoder.embed_text([item.text]))
        b2_seconds.append(time.time() - start)

    summary = {
        "prompts": n,
        "render_workers": pool._max_workers,
        "b4_seconds_per_prompt_median": float(np.median(seconds)),
        # The first call warms up the GPU, so it is left out.
        "decoder_seconds_per_prompt_median": float(np.median(decoder_seconds[1:])),
        "b2_seconds_per_prompt_median": float(np.median(b2_seconds[1:])),
        "machine": machine(),  # timings only mean something with the hardware that ran them
    }
    save_json(RESULTS / "optimize.json", summary)
    print(summary)
    for c, rows in table.groupby("budget"):
        print(f"budget {c}: " + "  ".join(f"{a} {s.mean():.2f}"
                                          for a, s in axis_scores(rows, items).items()))


if __name__ == "__main__":
    main()
