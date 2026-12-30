# zeroknob

Code and result files of the study **"Zero-Shot Text-to-Parameter Control of a Synthesizer via
Audio-Text Embeddings"** (B. Guiomar).

`zk` is the command-line tool of the study. It runs each step of the study inside a Docker
image.

## Prerequisites

- Linux on x86-64
- Docker with the Compose plugin
- An NVIDIA GPU with its driver (the study ran on a GPU with 4 GB of memory)
- NVIDIA Container Toolkit
- About 45 GB of free disk space to run the whole study, plus the Docker image
- Internet access for the first build and the first download of the CLAP checkpoints

## Getting started

```bash
git clone https://github.com/BrunoPss/zeroknob.git
cd zeroknob
./zk build
./zk test
```

The first build compiles Surge XT and takes about 15 minutes.

## Commands

Run a command with `./zk <command>`. `<encoder>` is `laion` or `msclap`.

### Setup

| Command | Description |
|---|---|
| `./zk help` | List the commands. |
| `./zk build` | Build the Docker image. |
| `./zk test` | Run ruff and pytest. |
| `./zk shell` | Open a shell inside the container. |
| `./zk reset` | Delete `data/` and `results/`, the result files of this repository included, to start the study again. Asks for confirmation. |

### Study steps

Run the steps in this order. [`docs/study_steps.md`](docs/study_steps.md) has the commands of the
study run, the time each one took and the files it wrote.

| Step | Command | Description |
|---|---|---|
| 1 | `./zk patch` | Build the Surge XT study patch (`assets/patch.fxp`). |
| 2 | `./zk check` | Check the synthesizer: same sound for the same parameters, and each parameter moves its metric. |
| 2b | `./zk listen synth` | Write parameter sweeps and random sounds as WAV files. |
| 3 | `./zk render` | Render the dataset. Continues where it stopped. |
| 4 | `./zk embed <encoder>` | Compute the CLAP audio embeddings. Continues where it stopped. |
| 5 | `./zk train <encoder>` | Train the decoders and compare their R² with k-NN and the mean. |
| 5b | `./zk curve <encoder>` | Learning curve: decoders trained on 10 to 100 % of the training data. |
| 5c | `./zk decay <encoder>` | Decay-time error by sustain level. |
| 6 | `./zk sigma <encoder>` | Choose the noise-injection level on the DEV prompts. Set it in the config, then run step 5 again. |
| 7 | `./zk gap <encoder>` | Measure the modality gap. |
| 8 | `./zk evaluate <encoder>` | Zero-shot results on the TEST prompts. |
| 8b | `./zk evaluate <encoder> --split test2` | The same on the TEST2 words (replication). |
| 9 | `./zk optimize` | CMA-ES baseline and speed comparison (LAION-CLAP only). |
| 10 | `./zk report` | Write the tables and figures to `results/`. |
| 11 | `./zk listen <encoder>` | Write the sounds of the TEST prompts for each method as WAV files. |

### Your own prompts

Available after step 5. The sounds are not part of the results.

| Command | Description |
|---|---|
| `./zk prompt <encoder> "<text>" [--method G0\|G1\|G3] [--seed N]` | Write the sound of a prompt as a WAV file and a Surge XT preset (`.fxp`). |

## Repository structure

```
zeroknob/
├── zk                    # command-line tool
├── compose.yaml          # Docker Compose service that zk runs
├── pyproject.toml        # Python project and dependencies
├── uv.lock               # locked dependency versions
├── LICENSE
├── README.md
├── assets/
│   └── patch.fxp         # Surge XT patch of the study
├── configs/
│   └── study.yaml        # every setting of the study
├── docker/
│   └── Dockerfile        # Docker image
├── docs/
│   └── study_steps.md    # study run: commands, times and result files
├── results/              # result files of the study run
│   ├── figures/          # figures written by ./zk report
│   ├── tables/           # tables written by ./zk report
│   └── *.csv, *.json     # files written by the other steps
├── src/
│   └── zeroknob/         # code that the steps share
├── steps/                # one script per study step
└── tests/
```

The steps also create `data/`, `cache/` and the WAV files of `results/listen/`, which are not in
the repository. The WAV files of the study run are attached to the release `v1.0.0`.

## Licence

GPL-3.0-or-later. See [`LICENSE`](LICENSE).
