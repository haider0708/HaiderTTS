# HaiderTTS

HaiderTTS is a Docker-first Tunisian Arabic text-to-speech project maintained by Haider. It rebuilds a complete TTS workflow from seed text collection through audio scraping, cleaning, manifest generation, ESPnet Tacotron2 training, Parallel WaveGAN vocoding, inference, evaluation, and model packaging.

The project is designed for reproducible local work on Windows + WSL2 + Docker Desktop with an NVIDIA GPU. The current runtime and configs were tuned around a GTX 1660 Super 6GB profile, with small smoke commands for fast verification and separate paper-mode commands for longer, quality-oriented runs.

## Current Status

The repository has two execution tracks:

- **Real smoke track:** uses real data source access, creates real ESPnet data directories, trains a tiny real Tacotron2 checkpoint, runs inference, and packages the result. This proves the system wiring, not final speech quality.
- **Paper-mode track:** recreates the larger Tunisian Arabic corpus path, prepares Arabic/Buckwalter/phoneme manifests, trains Tacotron2 from scratch or English transfer, trains a Parallel WaveGAN vocoder, evaluates outputs, and packages final artifacts.

Synthetic/offline commands are still available for contract testing, but they are clearly named `contract-smoke` and should not be confused with real model training.

## What The Project Contains

| Area | Path | Purpose |
| --- | --- | --- |
| Dataset recreation | `dataset_recreation/` | Seed normalization, Selenium scraping, audio download, MP3-to-WAV conversion, silence trimming, text conversion, and split generation. |
| ESPnet helpers | `espnet_experiments/` | Legacy recipe wrappers and Kaldi-style ESPnet data directory generation. |
| Operational CLIs | `scripts/` | End-to-end audit, seed fetch, real recreation, training, inference, transfer checkpoint audit, paper-mode evaluation, and packaging commands. |
| Training configs | `conf/` | Tiny smoke Tacotron2 config, paper-mode Tacotron2 configs, and Parallel WaveGAN config for a 6GB GPU profile. |
| Docker runtime | `docker/` and `compose.yaml` | Reproducible GPU-capable runtime with ESPnet, PyTorch CUDA, Chrome/Selenium, ffmpeg, and project dependencies. |
| Documentation | `docs/` | Full audit report, end-to-end runbook, paper-parity report, and recovery notes. |
| Tests | `tests/` | Unit tests and integration-style contract tests for data, schema, training command builders, packaging, and identity checks. |

Generated data, checkpoints, downloads, logs, and model outputs are intentionally ignored by Git. They are recreated by the commands in this README.

## Prerequisites

Install these on the host machine:

- Windows 10/11 with WSL2 enabled, or a Linux host with Docker.
- Docker Desktop with WSL2 backend enabled.
- NVIDIA driver and Docker GPU support.
- Git.
- Optional but useful on Windows: GNU Make. If Make is not available, use the direct Docker commands shown in `docs/e2e_runbook.md`.

Verify Docker and GPU access:

```bash
docker --version
docker compose version
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## Fresh Setup

Clone the repository:

```bash
git clone https://github.com/haider0708/HaiderTTS.git
cd HaiderTTS
```

Build the Docker image:

```bash
make docker-build
```

Verify the runtime:

```bash
make gpu-check
```

Expected runtime evidence:

- Docker image: `haidertts:legacy`
- Docker Compose service: `haidertts`
- `nvidia-smi` sees the NVIDIA GPU.
- PyTorch reports CUDA available.
- ESPnet and ESPnet2 import successfully.
- Chrome, Selenium, and ffmpeg are installed.

## Quick End-To-End Run

Use this to verify the project after a fresh clone:

```bash
make fetch-seed
make audit-data-real SAMPLE_LIMIT=3
make train-real-smoke SAMPLE_LIMIT=3 MAX_ITERS=2
make infer-real-smoke
make package-model
```

Expected artifacts:

- `downloads/seed/tunsi_english_data.csv`
- `data/raw/scraped/scrapped_tunisian_dataset.txt`
- `data/processed/complete_text_dataset.tsv`
- `data/manifests/train.tsv`
- `data/manifests/dev.tsv`
- `data/manifests/test.tsv`
- `espnet_work/data/train/text`
- `espnet_work/data/train/wav.scp`
- `exp/espnet_smoke_tacotron2/1epoch.pth`
- `outputs/espnet_smoke_inference.wav`
- `outputs/model_package/manifest.json`

The generated WAV from this tiny run is only a system check. It is not expected to sound natural.

## One-Command Audit

Run the full small audit:

```bash
make full-audit SAMPLE_LIMIT=3 MAX_ITERS=2
```

The audit records each phase with commands, exit codes, logs, schemas, artifacts, and blockers:

- structured log: `audit_runs/<timestamp>/audit.jsonl`
- human report: `docs/full_audit.md`
- per-phase logs: `audit_runs/<timestamp>/*.log`

Use this command after major changes to prove the whole smoke path still works.

## Data Pipeline

The real data pipeline has these stages:

1. **Seed fetch:** downloads or prepares a UTF-8 Tunisian Arabic seed CSV with a required `tn` column.
2. **Seed normalization:** writes the legacy-compatible `tunsi_english_data.csv` shape.
3. **Selenium scraping:** opens Derja.Ninja pages in Chrome and extracts sentence/audio metadata.
4. **Failure evidence:** saves failing URLs, exceptions, and scrape details when a page or audio source fails.
5. **Audio download:** downloads MP3 files from discovered audio URLs.
6. **Audio conversion:** converts MP3 to mono WAV.
7. **Silence trimming:** trims leading/trailing silence for cleaner TTS examples.
8. **Text manifests:** writes normalized Arabic text, Buckwalter text, and phoneme text.
9. **Split generation:** creates deterministic train/dev/test TSV files.
10. **ESPnet data prep:** creates Kaldi-style `text`, `wav.scp`, `utt2spk`, and `spk2utt`.

Run a small real sample:

```bash
make audit-data-real SAMPLE_LIMIT=10
```

Run the full paper data recreation with parallel workers:

```bash
make recreate-paper-data PAPER_WORKERS=12
```

Or tune each worker pool separately:

```bash
make recreate-paper-data PAPER_SCRAPE_WORKERS=8 PAPER_DOWNLOAD_WORKERS=12 PAPER_PROCESS_WORKERS=12
```

## Training Tracks

### Contract Smoke

This uses synthetic/offline artifacts to validate command contracts quickly:

```bash
make contract-smoke
```

Use it for fast local checks only. It does not train a real TTS model.

### Real ESPnet Smoke

This trains a tiny real ESPnet Tacotron2 checkpoint:

```bash
make train-real-smoke SAMPLE_LIMIT=3 MAX_ITERS=2
make infer-real-smoke
make package-model
```

Key outputs:

- checkpoint: `exp/espnet_smoke_tacotron2/1epoch.pth`
- inference WAV: `outputs/espnet_smoke_inference.wav`
- package: `outputs/model_package/`

### Paper-Mode From Scratch

This uses the paper-style phoneme path and from-scratch Tacotron2 config:

```bash
make recreate-paper-data
make prepare-paper-manifests
make train-paper-from-scratch
```

For a short verification run:

```bash
make train-paper-from-scratch PAPER_MAX_EPOCH=1 PAPER_ITERS_PER_EPOCH=2
```

### Paper-Mode English Transfer

This downloads/audits the ESPnet LJSpeech Tacotron2 checkpoint, then runs transfer training:

```bash
make audit-transfer
make train-paper-transfer-english
```

For a small load/resume verification:

```bash
make train-paper-transfer-english PAPER_MAX_EPOCH=1 PAPER_ITERS_PER_EPOCH=1 PAPER_BATCH_BINS=10000
```

### Paper-Mode Vocoder

Train the Parallel WaveGAN vocoder path:

```bash
make train-paper-vocoder
```

Then synthesize with the acoustic model and vocoder:

```bash
make infer-paper
```

## Evaluation

Run paper-mode evaluation:

```bash
make evaluate-paper
```

The evaluation tooling prepares:

- objective metric report where available
- generated sample listings
- MOS listening set TSV
- evidence for unavailable external ASR/MOS resources

MOS is subjective and must be collected manually. The project prepares the listening set but does not invent MOS scores.

## Model Packaging

Package the real smoke model:

```bash
make package-model
```

Package the paper-mode model:

```bash
make package-paper-model
```

Packages include the checkpoint, config, token list, metadata, and reload notes. Large generated packages stay out of Git by design.

## Useful Make Targets

| Target | Purpose |
| --- | --- |
| `make docker-build` | Build `haidertts:legacy`. |
| `make shell` | Open a shell inside the Docker runtime. |
| `make gpu-check` | Verify NVIDIA, CUDA, ESPnet, Chrome, Selenium, and ffmpeg. |
| `make fetch-seed` | Fetch the Tunisian Arabic seed source. |
| `make audit-data-real SAMPLE_LIMIT=10` | Run a small real data recreation. |
| `make train-real-smoke MAX_ITERS=2` | Train a tiny real ESPnet checkpoint. |
| `make infer-real-smoke` | Run inference from the tiny real checkpoint. |
| `make package-model` | Package the real smoke checkpoint. |
| `make full-audit SAMPLE_LIMIT=3 MAX_ITERS=2` | Run the full small audit. |
| `make recreate-paper-data PAPER_WORKERS=12` | Recreate the larger paper-mode corpus path. |
| `make train-paper-transfer-english` | Run English-transfer Tacotron2 training. |
| `make train-paper-vocoder` | Train the Parallel WaveGAN vocoder. |
| `make evaluate-paper` | Generate evaluation outputs. |
| `make package-paper-model` | Package paper-mode model artifacts. |
| `make test` | Run Python tests locally. |

## Direct Docker Examples

If Make is unavailable:

```bash
docker compose build haidertts
docker compose run --rm haidertts bash -lc "nvidia-smi && python -m scripts.check_runtime --require-cuda --require-espnet"
docker compose run --rm haidertts python -m scripts.fetch_seed_source --output-dir downloads/seed
docker compose run --rm haidertts python -m scripts.recreate_legacy_pipeline --seed-source downloads/seed/tunsi_english_data.csv --output-root data --espnet-work-dir espnet_work --sample-limit 3
docker compose run --rm haidertts python -m scripts.espnet_smoke_train --data-dir espnet_work/data --exp-dir exp/espnet_smoke_tacotron2 --config conf/smoke_tacotron2.yaml --max-iters 2 --ngpu 1
docker compose run --rm haidertts python -m scripts.espnet_infer --checkpoint exp/espnet_smoke_tacotron2/1epoch.pth --output-dir outputs/espnet_smoke --output-wav outputs/espnet_smoke_inference.wav --text espnet_work/data/test/text --ngpu 1
```

## Development Workflow

Run tests before pushing changes:

```bash
python -m pytest tests -q
docker compose config
```

Run Docker tests when the image is available:

```bash
docker compose run --rm haidertts python -m pytest tests -q
```

Keep generated outputs out of Git:

- `data*/`
- `downloads/`
- `espnet_work*/`
- `exp/`
- `outputs/`
- `audit_runs/`
- `dump/`

## Troubleshooting

| Problem | What To Check |
| --- | --- |
| Docker cannot see GPU | Run `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`. Update NVIDIA driver or Docker Desktop GPU settings if it fails. |
| `make` is missing on Windows | Use the direct Docker commands in this README or install GNU Make in WSL. |
| Derja.Ninja scraping fails | Check saved failure logs and HTML/screenshot evidence in the audit output. Some failures can be external network/source issues. |
| Audio download fails | Inspect the failing URL, HTTP status, and saved exception. Retry with fewer workers if the source throttles. |
| Training runs out of memory | Lower `PAPER_BATCH_BINS`, reduce workers, use tiny verification epochs first, then resume. |
| Transfer checkpoint fails | Run `make audit-transfer` and verify the Tacotron2 LJSpeech checkpoint is downloaded and loadable. |
| Inference creates poor audio | Tiny smoke checkpoints prove mechanics only. Use full paper-mode training and vocoder training for quality experiments. |

## Repository Publishing

This repository is intended to be published at:

```bash
https://github.com/haider0708/HaiderTTS.git
```

From a clean local folder:

```bash
git init
git branch -M main
git remote add origin https://github.com/haider0708/HaiderTTS.git
git add .
git commit -m "Initial HaiderTTS recovery project"
git push -u origin main
```

## Ownership And Provenance

HaiderTTS is maintained by Haider. Third-party data sources, frameworks, checkpoints, and licenses are documented in `NOTICE.md` and `LICENCE.md`. Keep those files with redistributed code, model packages, reports, or research outputs.
