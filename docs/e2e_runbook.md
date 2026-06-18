# HaiderTTS End-to-End Runbook

This runbook separates the real recovered path from the synthetic contract path.

## Prerequisites

- Docker Desktop with WSL2 GPU support enabled.
- NVIDIA driver visible to containers.
- Enough disk for the ESPnet GPU base image and training artifacts.
- Network access to Hugging Face, Derja.Ninja, static Derja.Ninja audio URLs, and Zenodo.

On this Windows PowerShell environment GNU `make` was not installed, so every Make target below also has the direct command used by the audit.

## Full Audit

Preferred:

```bash
make full-audit SAMPLE_LIMIT=3 MAX_ITERS=2
```

PowerShell/direct:

```powershell
python -m scripts.audit_pipeline --sample-limit 3 --max-iters 2 --run-dir audit_runs/full-current
```

Expected report:

- `docs/full_audit.md`
- `audit_runs/<run>/audit.jsonl`
- `audit_runs/<run>/*.log`

## Docker And GPU

```bash
make docker-build
make gpu-check
```

Direct:

```powershell
docker compose build haidertts
docker compose run --rm haidertts bash -lc "nvidia-smi && python -m scripts.check_runtime --require-cuda --require-espnet"
```

Expected evidence:

- image `haidertts:legacy`
- PyTorch CUDA available
- ESPnet and ESPnet2 importable
- Chrome, Selenium, and ffmpeg available

## Real Data Recreation

```bash
make fetch-seed
make audit-data-real SAMPLE_LIMIT=3
```

Direct:

```powershell
docker compose run --rm haidertts python -m scripts.fetch_seed_source --output-dir downloads/seed
docker compose run --rm haidertts python -m scripts.recreate_legacy_pipeline --seed-source downloads/seed/tunsi_english_data.csv --output-root data --espnet-work-dir espnet_work --sample-limit 3
```

Expected artifacts:

- `downloads/seed/tunsi_english_data.csv`
- `data/raw/scraped/scrapped_tunisian_dataset.txt`
- `data/raw/mp3/*.mp3`
- `data/processed/wav/*.wav`
- `data/processed/complete_text_dataset.tsv`
- `data/manifests/train.tsv`, `dev.tsv`, `test.tsv`
- `espnet_work/data/{train,dev,test}/text`
- `espnet_work/data/{train,dev,test}/wav.scp`
- `espnet_work/data/{train,dev,test}/utt2spk`
- `espnet_work/data/{train,dev,test}/spk2utt`

If one Derja.Ninja search page changes shape but other words produce usable rows, failure evidence is kept in `data/raw/scraped/scrape_failures.jsonl` and `data/raw/scraped/failures/`.

## Real ESPnet Smoke Training

```bash
make train-real-smoke SAMPLE_LIMIT=3 MAX_ITERS=2
```

Direct:

```powershell
docker compose run --rm haidertts python -m scripts.espnet_smoke_train --data-dir espnet_work/data --exp-dir exp/espnet_smoke_tacotron2 --config conf/smoke_tacotron2.yaml --max-iters 2 --ngpu 1
```

Expected artifacts:

- `exp/espnet_smoke_tacotron2/1epoch.pth`
- `exp/espnet_smoke_tacotron2/checkpoint.pth`
- `exp/espnet_smoke_tacotron2/config.yaml`
- `exp/espnet_smoke_tacotron2/tokens.txt`

This is intentionally tiny and proves mechanics only.

## Real ESPnet Inference

```bash
make infer-real-smoke
```

Direct:

```powershell
docker compose run --rm haidertts python -m scripts.espnet_infer --checkpoint exp/espnet_smoke_tacotron2/1epoch.pth --output-dir outputs/espnet_smoke --output-wav outputs/espnet_smoke_inference.wav --text espnet_work/data/test/text --ngpu 1
```

Expected artifacts:

- `outputs/espnet_smoke/wav/*.wav`
- `outputs/espnet_smoke_inference.wav`

## Model Package

```bash
make package-model
```

Direct:

```powershell
docker compose run --rm haidertts python -m scripts.package_model --checkpoint exp/espnet_smoke_tacotron2/1epoch.pth --config exp/espnet_smoke_tacotron2/config.yaml --token-list exp/espnet_smoke_tacotron2/tokens.txt --output-dir outputs/model_package --metadata "{}"
```

Expected artifacts:

- `outputs/model_package/1epoch.pth`
- `outputs/model_package/config.yaml`
- `outputs/model_package/tokens.txt`
- `outputs/model_package/manifest.json`
- `outputs/model_package/README.md`

## Paper-Parity Reproduction

The paper-parity workflow is intentionally separate from the real smoke workflow. It uses:

- `data_paper/` for full recreated corpus artifacts.
- `espnet_work_paper/` for Arabic/Buckwalter/phoneme ESPnet data directories.
- `exp/paper/` for paper-mode checkpoints.
- `outputs/paper/` for inference, evaluation, and final packages.

Recommended order:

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

Direct PowerShell equivalents:

```powershell
docker compose run --rm haidertts python -m scripts.recreate_legacy_pipeline --seed-source downloads/seed/tunsi_english_data.csv --output-root data_paper --espnet-work-dir espnet_work_paper
docker compose run --rm haidertts python -m scripts.prepare_paper_manifests --processed-dir data_paper/processed --manifest-root data_paper/manifests --espnet-work-dir espnet_work_paper --alphabets ar,bw,phn
docker compose run --rm haidertts python -m scripts.paper_parity --data-root data_paper --manifest-root data_paper/manifests/phn --espnet-data-dir espnet_work_paper/data_phn --exp-root exp/paper --outputs-root outputs/paper --output-path docs/paper_parity.md
docker compose run --rm haidertts python -m scripts.espnet_paper_train --profile from_scratch --data-dir espnet_work_paper/data_phn --exp-dir exp/paper/from_scratch --ngpu 1
docker compose run --rm haidertts python -m scripts.espnet_paper_train --profile transfer_english --data-dir espnet_work_paper/data_phn --exp-dir exp/paper/transfer_english --pretrained-dir downloads/pretrained/extracted --ngpu 1
docker compose run --rm haidertts python -m scripts.paper_vocoder --config conf/paper_parallel_wavegan_6gb.yaml --train-dumpdir dump/paper/vocoder/train/raw --dev-dumpdir dump/paper/vocoder/dev/raw --outdir exp/paper/parallel_wavegan
docker compose run --rm haidertts python -m scripts.paper_infer --checkpoint exp/paper/transfer_english/checkpoint.pth --train-config exp/paper/transfer_english/config.yaml --text espnet_work_paper/data_phn/test/text --output-dir outputs/paper/inference --output-wav outputs/paper/paper_inference.wav --vocoder-checkpoint exp/paper/parallel_wavegan/checkpoint.pkl --vocoder-config conf/paper_parallel_wavegan_6gb.yaml --ngpu 1 --require-vocoder
docker compose run --rm haidertts python -m scripts.evaluate_paper --reference-text espnet_work_paper/data_phn/test/text --output-dir outputs/paper/evaluation --mos-test-text espnet_work_paper/data_phn/test/text
docker compose run --rm haidertts python -m scripts.package_paper_model --output-dir outputs/paper/model_package --from-scratch-checkpoint exp/paper/from_scratch/checkpoint.pth --transfer-english-checkpoint exp/paper/transfer_english/checkpoint.pth --vocoder-checkpoint exp/paper/parallel_wavegan/checkpoint.pkl --config exp/paper/transfer_english/config.yaml --token-list exp/paper/transfer_english/tokens.txt --evaluation-report outputs/paper/evaluation/evaluation_report.json --metadata "{""paper_mode"":true,""gpu"":""GTX 1660 Super 6GB""}"
```

For a tiny command/path check, use:

```bash
make recreate-paper-data PAPER_SAMPLE_LIMIT=10
make train-paper-from-scratch PAPER_MAX_EPOCH=1 PAPER_ITERS_PER_EPOCH=2
make train-paper-transfer-english PAPER_MAX_EPOCH=1 PAPER_ITERS_PER_EPOCH=1 PAPER_BATCH_BINS=10000
```

For the full paper data recreation with concurrency, choose a worker count that your machine can handle. A GTX 1660 Super machine with enough RAM can try 10-12 workers for scraping/download/conversion:

```bash
make recreate-paper-data PAPER_WORKERS=12
```

Direct PowerShell equivalent:

```powershell
docker compose run --rm haidertts python -m scripts.recreate_legacy_pipeline --seed-source downloads/seed/tunsi_english_data.csv --output-root data_paper --espnet-work-dir espnet_work_paper --workers 12
```

You can tune phases independently if Chrome is the bottleneck:

```powershell
docker compose run --rm haidertts python -m scripts.recreate_legacy_pipeline --seed-source downloads/seed/tunsi_english_data.csv --output-root data_paper --espnet-work-dir espnet_work_paper --scrape-workers 8 --download-workers 12 --process-workers 12
```

Expected paper-parity artifacts:

- `docs/paper_parity.md`
- `data_paper/processed/complete_text_dataset.tsv`
- `data_paper/processed/complete_text_dataset_buckwalter.tsv`
- `data_paper/processed/complete_text_dataset_phonemes.tsv`
- `data_paper/manual_review/paper_manual_review.jsonl`
- `espnet_work_paper/data_phn/{train,dev,test}/text`
- `exp/paper/from_scratch/`
- `exp/paper/transfer_english/`
- `exp/paper/parallel_wavegan/`
- `outputs/paper/inference/`
- `outputs/paper/evaluation/evaluation_report.json`
- `outputs/paper/evaluation/mos_listening_set.tsv`
- `outputs/paper/model_package/manifest.json`

The evaluation command records an ASR blocker when no Tunisian ASR hypothesis file is supplied. This is expected until the referenced ASR system is configured and run against synthesized audio.

## Transfer Checkpoint Audit

```bash
make audit-transfer
```

Direct:

```powershell
docker compose run --rm haidertts python -m scripts.download_zenodo_checkpoint --output-dir downloads/pretrained --model tacotron2_ljspeech
docker compose run --rm haidertts python -m scripts.audit_transfer --pretrained-dir downloads/pretrained --load-with-espnet --expected-tts tacotron2
```

Expected evidence:

- Zenodo zip under `downloads/pretrained/`
- archive integrity passes
- selected archive is `tts_train_tacotron2_raw_phn_tacotron_g2p_en_no_space_train.loss.best.zip`
- config and checkpoint candidates are discovered
- `TTSTask.build_model_from_file(...)` loads the extracted checkpoint as `ESPnetTTSModel` with `tts=tacotron2`

Tiny transfer verification:

```powershell
docker compose run --rm haidertts python -m scripts.espnet_paper_train --profile transfer_english --data-dir espnet_work_paper/data_phn --exp-dir exp/paper/transfer_english_tacotron2_tiny_verify --pretrained-dir downloads/pretrained/extracted --max-epoch 1 --num-iters-per-epoch 1 --batch-bins 10000 --ngpu 1
docker compose run --rm haidertts python -m scripts.paper_infer --checkpoint exp/paper/transfer_english_tacotron2_tiny_verify/1epoch.pth --train-config exp/paper/transfer_english_tacotron2_tiny_verify/config.yaml --text espnet_work_paper/data_phn/test/text --output-dir outputs/paper/transfer_english_tiny_verify_inference --output-wav outputs/paper/transfer_english_tiny_verify_inference.wav --ngpu 1
```

## Synthetic Contract Smoke

```bash
make contract-smoke SAMPLE_LIMIT=3 MAX_ITERS=2
```

This path writes `data_contract/`, `espnet_work_contract/`, `exp/smoke_tacotron2/checkpoint_smoke_2.pth`, and `outputs/smoke_inference.wav`. It is useful offline, but it is not evidence of real TTS training.

## Troubleshooting

- If `make` is missing on Windows, use the direct PowerShell commands above or run from WSL.
- If Docker build stalls on the ESPnet base image, retry; the large layers resume from Docker cache.
- If PyTorch reports no CUDA device, fix Docker Desktop GPU/WSL2/NVIDIA runtime before training.
- If real scraping fails completely, inspect `audit_runs/<run>/real_data_recreation.log` and any files under `data/raw/scraped/failures/`.
- If ESPnet training resumes from an old checkpoint unexpectedly, remove or archive `exp/espnet_smoke_tacotron2/` and rerun training.
