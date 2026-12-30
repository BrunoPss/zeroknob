"""Try your own prompts: text → parameters → a WAV file and a Surge XT preset.

    ./zk prompt laion "a bright synth sound"
    ./zk prompt laion "a dark synth sound" "a plucky synth bass" --method G1 --seed 2

Each prompt goes through CLAP's text encoder and one trained decoder (needs ./zk train first):

    G0  plain decoder, text embedding as it is (default)
    G1  plain decoder, text embedding after mean shift (also needs ./zk embed)
    G3  noise-injection decoder, text as it is (also needs noise_sigma set and ./zk train again)

The predicted parameters are rendered like every other sound in the study, and saved as an .fxp
preset (the study patch with those parameters) that opens in Surge XT 1.3.4. The parameters and
the four metrics are printed. Not part of the study's results: prompts typed here are anecdotes,
the TEST prompts in ./zk evaluate are the evidence.

Writes results/prompt/<encoder>/<prompt>_<method>_seed<seed>.{wav,fxp}.
"""

import argparse
import multiprocessing
import os
import re

import soundfile as sf

from zeroknob import clap, metrics, synth
from zeroknob.config import DATA, ENCODERS, RESULTS, load_config
from zeroknob.data import load_dataset
from zeroknob.decoder import Mlp
from zeroknob.gap import mean_shift
from zeroknob.prompts import prompts


def file_stem(text: str, method: str, seed: int) -> str:
    """'A bright synth sound!' → 'a-bright-synth-sound_G0_seed0'."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not slug:
        raise SystemExit(f"prompt {text!r} has no letters or digits to name the files")
    return f"{slug}_{method}_seed{seed}"


def save_preset_and_exit(p, path) -> None:
    synth.save_preset(p, path)
    # Leave at once: after savePatch, surgepy prints a harmless stack trace on a normal shutdown.
    os._exit(0)


def save_preset(p, path) -> None:
    """Save each preset in a fresh process (see synth.build_patch for why)."""
    process = multiprocessing.get_context("spawn").Process(target=save_preset_and_exit,
                                                           args=(p, path))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise SystemExit(f"saving {path} failed (exit code {process.exitcode})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("encoder", choices=ENCODERS)
    parser.add_argument("prompts", nargs="+", help="one or more sound descriptions")
    parser.add_argument("--method", choices=["G0", "G1", "G3"], default="G0")
    parser.add_argument("--seed", type=int, default=0, help="decoder seed (default 0)")
    args = parser.parse_args()

    cfg = load_config()
    sr = cfg["render"]["sample_rate"]
    stems = [file_stem(text, args.method, args.seed) for text in args.prompts]

    if args.method == "G3":
        sigma = cfg["noise_sigma"][args.encoder]
        if sigma is None:
            raise SystemExit(f"G3 needs noise_sigma.{args.encoder} in configs/study.yaml "
                             f"(./zk sigma {args.encoder}, then ./zk train {args.encoder})")
        model_file = DATA / "models" / args.encoder / f"noise{sigma}_seed{args.seed}.pt"
    else:
        model_file = DATA / "models" / args.encoder / f"plain_seed{args.seed}.pt"
    if not model_file.exists():
        raise SystemExit(f"{model_file.relative_to(DATA.parent)} missing; "
                         f"run ./zk train {args.encoder} first")

    encoder = clap.load_encoder(args.encoder)
    text = encoder.embed_text(args.prompts)
    if args.method == "G1":
        mean_text = encoder.embed_text([p.text for p in prompts("dev")]).mean(axis=0)
        mean_audio = load_dataset(args.encoder)["train"].emb.mean(axis=0)
        text = mean_shift(text, mean_text, mean_audio)
    del encoder

    model = Mlp.load(model_file, text.shape[1], len(synth.parameters()))
    P = model.predict(text)
    audio = synth.render_many(P)

    out = RESULTS / "prompt" / args.encoder
    out.mkdir(parents=True, exist_ok=True)
    for prompt_text, stem, p, x in zip(args.prompts, stems, P, audio, strict=True):
        sf.write(out / f"{stem}.wav", x, sr, subtype="PCM_16")
        save_preset(p, out / f"{stem}.fxp")
        m = metrics.compute(x, sr)
        print(f"\n'{prompt_text}' ({args.method}, seed {args.seed})")
        print(f"  wrote {(out / stem).relative_to(RESULTS.parent)}.wav and .fxp")
        for name, value in zip(synth.parameter_names(), p, strict=True):
            print(f"  {name:<17} {value:.3f}")
        print(f"  centroid {m['centroid']:.0f} Hz, attack {m['attack_time']:.3f} s, "
              f"duration {m['duration']:.2f} s, crest factor {m['crest_factor']:.1f} dB")


if __name__ == "__main__":
    main()
