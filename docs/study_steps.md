# Study runbook

The commands of the study run, in the order they were run, with the time each one took and the
files it wrote. The step numbers are the ones of `./zk help`.

## Environment

| Component | Used in the run |
|---|---|
| CPU | Intel Core Ultra 7 265H, 16 cores |
| GPU | NVIDIA RTX 500 Ada Generation Laptop GPU |
| GPU driver | 595.99.02 |
| CUDA | 12.6 |
| Docker | 29.10.0 |
| Python | 3.11.17 |
| PyTorch | 2.14.1 |
| Render processes | 16 |

## Steps

Times with `~` or `<` are read from file timestamps. A `<` time includes the pause before the
command was typed. The other times were printed by the step, and `–` means not recorded.

### 1. Setup

| Step | Command | Description | Time | Results |
|---|---|---|---|---|
| 0 | `./zk build` | Build the Docker image | – | image `zeroknob` |
| 0 | `./zk test` | Run the tests | – | |
| 1 | `./zk patch` | Build the Surge XT study patch | – | `assets/patch.fxp` |
| 2 | `./zk check` | Check the synthesizer | – | `results/check.csv`, `results/check.json` |
| 2b | `./zk listen synth` | Parameter sweeps and random sounds as WAV files | < 20 s | `results/listen/synth/` |

### 2. Dataset

| Step | Command | Description | Time | Results |
|---|---|---|---|---|
| 3 | `./zk render` | Render 100,000 sounds | 47 min 31 s | `data/dataset/`, `results/render.json` |
| 4 | `./zk embed laion` | LAION-CLAP audio embeddings | 34 min 39 s | `data/embeddings/laion/` |
| 4 | `./zk embed msclap` | MS-CLAP audio embeddings | 19 min 7 s | `data/embeddings/msclap/` |

### 3. Decoders

First for `laion`, then for `msclap`.

| Step | Command | Description | Time | Results |
|---|---|---|---|---|
| 5 | `./zk train laion` | Train the plain decoders | ~ 2 min | `data/models/laion/`, `results/decoder_r2_laion.csv` |
| 5b | `./zk curve laion` | Learning curve | < 5 min | `results/curve_r2_laion.csv`, `results/curve_dev_laion.csv` |
| 6 | `./zk sigma laion` | Noise level on the DEV prompts | < 4 min | `results/sigma_laion.csv` |
| 6 | edit `configs/study.yaml` | Set `noise_sigma.laion: 0.02` | by hand | `configs/study.yaml` |
| 5 | `./zk train laion` | Train the noise-injection decoders | ~ 2 min | `data/models/laion/`, `results/decoder_r2_laion.csv` |
| 5 | `./zk train msclap` | Train the plain decoders | ~ 3 min | `data/models/msclap/`, `results/decoder_r2_msclap.csv` |
| 5b | `./zk curve msclap` | Learning curve | < 5 min | `results/curve_r2_msclap.csv`, `results/curve_dev_msclap.csv` |
| 6 | `./zk sigma msclap` | Noise level on the DEV prompts | < 3 min | `results/sigma_msclap.csv` |
| 6 | edit `configs/study.yaml` | Set `noise_sigma.msclap: 0.02` | by hand | `configs/study.yaml` |
| 5 | `./zk train msclap` | Train the noise-injection decoders | < 3 min | `data/models/msclap/`, `results/decoder_r2_msclap.csv` |
| 6 | `git commit` | Commit the noise levels before the TEST prompts are run | by hand | |

### 4. Evaluation on the TEST prompts

| Step | Command | Description | Time | Results |
|---|---|---|---|---|
| 7 | `./zk gap laion` | Measure the modality gap | < 2 min | `results/gap_laion.csv`, `results/gap_laion.json` |
| 8 | `./zk evaluate laion` | Zero-shot results | < 6 min | `results/evaluate_laion.csv` |
| 7 | `./zk gap msclap` | Measure the modality gap | < 2 min | `results/gap_msclap.csv`, `results/gap_msclap.json` |
| 8 | `./zk evaluate msclap` | Zero-shot results | < 5 min | `results/evaluate_msclap.csv` |
| 9 | `./zk optimize` | CMA-ES baseline and speed comparison | 10 min 7 s of search | `results/optimize.csv`, `results/optimize.json` |
| 10 | `./zk report` | Tables and figures | – | `results/tables/`, `results/figures/` |
| 11 | `./zk listen laion` | Sounds of the TEST prompts as WAV files | < 3 min | `results/listen/laion/` |
| 11 | `./zk listen msclap` | Sounds of the TEST prompts as WAV files | < 1 min | `results/listen/msclap/` |

### 5. Replication on the TEST2 words

| Step | Command | Description | Time | Results |
|---|---|---|---|---|
| 8b | `./zk evaluate laion --split test2` | Zero-shot results | < 5 min | `results/evaluate_laion_test2.csv` |
| 8b | `./zk evaluate msclap --split test2` | Zero-shot results | < 4 min | `results/evaluate_msclap_test2.csv` |
| 10 | `./zk report` | Tables and figures, now with the replication | < 1 min | `results/tables/`, `results/figures/` |

### 6. Decay-time analysis

| Step | Command | Description | Time | Results |
|---|---|---|---|---|
| 5c | `./zk decay laion` | Decay-time error by sustain level | – | `results/decay_by_sustain_laion.csv` |
| 5c | `./zk decay msclap` | Decay-time error by sustain level | < 5 s | `results/decay_by_sustain_msclap.csv` |
