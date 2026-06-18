# HaiderTTS Recovery Workflow

This recovery keeps four paths:

1. **Real ESPnet smoke path**: uses the replacement seed source, Selenium, Derja.Ninja, real downloaded audio, WAV conversion, ESPnet `data/`, a tiny ESPnet Tacotron2 training run, and ESPnet inference.
2. **Contract smoke path**: deterministic, offline-friendly, uses the seed CSV plus generated short WAV files. It proves the repo can normalize data, create legacy TSVs, generate ESPnet `data/`, write a checkpoint artifact, and produce an inference WAV.
3. **Real recreation path**: uses a replacement `tunsi_english_data.csv` seed source, Selenium, Derja.Ninja, audio download, WAV generation, split generation, and ESPnet `data/`.
4. **Paper-parity path**: uses isolated `data_paper/`, `espnet_work_paper/`, `exp/paper/`, and `outputs/paper/` directories to reproduce the LREC paper corpus, phoneme manifests, Tacotron2 recipes, Parallel WaveGAN vocoder, evaluation, and packaging.

## Replacement Seed Source

The README's original Kaggle URL currently returns 404. The public Hugging Face dataset `achermiti/derja` contains the same legacy filename, `tunsi_english_data.csv`, and is the configured replacement source.

Fetch it with:

```bash
make docker-build
make fetch-seed
```

Without Docker, use:

```bash
python -m scripts.fetch_seed_source --output-dir downloads/seed
```

## Real End-to-End Smoke

With Docker:

```bash
make docker-build
make gpu-check
make fetch-seed
make audit-data-real SAMPLE_LIMIT=3
make train-real-smoke SAMPLE_LIMIT=3 MAX_ITERS=2
make infer-real-smoke
make package-model
```

Expected real artifacts:

- `data/processed/complete_text_dataset.tsv`
- `espnet_work/data/train/text`
- `exp/espnet_smoke_tacotron2/1epoch.pth`
- `outputs/espnet_smoke_inference.wav`
- `outputs/model_package/manifest.json`

The real smoke checkpoint is an ESPnet checkpoint, but it is intentionally too small for speech quality.

## Contract Smoke

With Docker:

```bash
make contract-smoke SAMPLE_LIMIT=3 MAX_ITERS=2
```

Without Docker:

```bash
python -m scripts.recreate_dataset --seed-source tests/fixtures/seed_source.csv --output-root data --espnet-work-dir espnet_work --sample-limit 10
python -m scripts.smoke_train --espnet-data-dir espnet_work/data --exp-dir exp/smoke_tacotron2 --max-iters 2
python -m scripts.infer_smoke --checkpoint exp/smoke_tacotron2/checkpoint_smoke_2.pth --text "سلام تونس" --output outputs/smoke_inference.wav
```

Expected artifacts:

- `data/processed/complete_text_dataset.tsv`
- `espnet_work/data/train/text`
- `exp/smoke_tacotron2/checkpoint_smoke_2.pth`
- `outputs/smoke_inference.wav`

The smoke checkpoint is a contract artifact, not a quality TTS model.

## Real Recreation

After `make fetch-seed`, run:

```bash
make recreate-data-real SAMPLE_LIMIT=10
```

This path needs Chrome/Selenium, network access to Derja.Ninja, and `ffmpeg`. It writes the same legacy filenames under `data/`, then creates ESPnet data directories under `espnet_work/data`.

## Paper Parity

The paper-parity target is stricter than smoke. It tracks the paper claims explicitly: 1493 clips, about 3 hours, 44.1kHz mono speaker, train/dev/test counts of 1384/65/44, Buckwalter and phoneme conversion with `sil` boundaries, Tacotron2 from scratch, English LJSpeech transfer, Parallel WaveGAN, MCD/WER/CER, and manual MOS.

```bash
make recreate-paper-data
make prepare-paper-manifests
make audit-paper-data
make train-paper-from-scratch
make train-paper-transfer-english
make train-paper-vocoder
make infer-paper
make evaluate-paper
make package-paper-model
```

For a short command/path check:

```bash
make recreate-paper-data PAPER_SAMPLE_LIMIT=10
make train-paper-from-scratch PAPER_MAX_EPOCH=1 PAPER_ITERS_PER_EPOCH=2
```

The paper acceptance report is `docs/paper_parity.md`. The manual review manifest is `data_paper/manual_review/paper_manual_review.jsonl`.

For full data recreation with parallel workers, use:

```bash
make recreate-paper-data PAPER_WORKERS=12
```

If Chrome instances are too heavy, tune each phase separately with `PAPER_SCRAPE_WORKERS`, `PAPER_DOWNLOAD_WORKERS`, and `PAPER_PROCESS_WORKERS`.

## Full Audit

```bash
make full-audit SAMPLE_LIMIT=3 MAX_ITERS=2
```

The latest verified audit report is `docs/full_audit.md`. Per-phase logs are under the recorded `audit_runs/<run>/` directory.

## Legacy ESPnet Notes

The recovered Docker image uses `espnet/espnet:gpu-latest` as the CUDA-capable base and installs pinned `espnet==202402` via pip because the current upstream base image does not expose the ESPnet2 source package expected by this repo. The tiny recovered training command calls `python -m espnet2.bin.tts_train` directly.

For the original recipe directories, run inside the container after recreating the data:

```bash
docker compose run --rm haidertts bash
cd espnet_experiments/running_from_scratch
./run.sh /workspace/data/processed /workspace/data/manifests ar /workspace/espnet_experiments/running_from_scratch/train_tacotron2.yaml
```

For transfer learning, first cache the Zenodo model:

```bash
make download-pretrained
make audit-transfer
```

Then follow `espnet_experiments/transfer_learning/README.md`, replacing the checkpoint path with the file under `downloads/pretrained`.

The transfer audit now selects the ESPnet LJSpeech Tacotron2 checkpoint, verifies archive integrity, and loads the extracted Zenodo checkpoint through `espnet2.tasks.tts.TTSTask.build_model_from_file` with `tts=tacotron2`. A tiny transfer verification checkpoint can be produced with:

```bash
make train-paper-transfer-english PAPER_MAX_EPOCH=1 PAPER_ITERS_PER_EPOCH=1 PAPER_BATCH_BINS=10000
```
