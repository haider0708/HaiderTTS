# HaiderTTS Full Audit

Generated: 2026-06-18T10:32:12+00:00
Run directory: `audit_runs\transfer-fix-20260618-1026`

## Summary

| Status | Count |
| --- | ---: |
| PASSED | 17 |
| FAILED | 0 |
| BLOCKED_EXTERNAL | 0 |
| SKIPPED | 0 |

## Phase Evidence

| Phase | Status | Command | Evidence log | Artifacts | Blocker |
| --- | --- | --- | --- | --- | --- |
| environment | PASSED | `python/platform inspection` | `` |  |  |
| git_status | PASSED | `git status --short --branch` | `audit_runs\transfer-fix-20260618-1026\git_status.log` |  |  |
| docker_build | PASSED | `docker compose build haidertts` | `audit_runs\transfer-fix-20260618-1026\docker_build.log` |  |  |
| docker_config | PASSED | `docker compose config` | `audit_runs\transfer-fix-20260618-1026\docker_config.log` |  |  |
| gpu_check | PASSED | `docker compose run --rm haidertts bash -lc nvidia-smi && python -m scripts.check_runtime --require-cuda --require-espnet` | `audit_runs\transfer-fix-20260618-1026\gpu_check.log` |  |  |
| unit_tests | PASSED | `C:\Users\haydar\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests -q` | `audit_runs\transfer-fix-20260618-1026\unit_tests.log` |  |  |
| seed_fetch | PASSED | `C:\Users\haydar\AppData\Local\Programs\Python\Python312\python.exe -m scripts.fetch_seed_source --output-dir downloads/seed` | `audit_runs\transfer-fix-20260618-1026\seed_fetch.log` | downloads/seed/tunsi_english_data.csv |  |
| real_data_recreation | PASSED | `docker compose run --rm haidertts python -m scripts.recreate_legacy_pipeline --seed-source downloads/seed/tunsi_english_data.csv --output-root data --espnet-work-dir espnet_work --sample-limit 3` | `audit_runs\transfer-fix-20260618-1026\real_data_recreation.log` | data/raw/scraped/scrapped_tunisian_dataset.txt<br>data/processed/complete_text_dataset.tsv<br>espnet_work/data/train/text<br>espnet_work/data/train/wav.scp |  |
| contract_data_fallback | PASSED | `C:\Users\haydar\AppData\Local\Programs\Python\Python312\python.exe -m scripts.recreate_dataset --seed-source tests/fixtures/seed_source.csv --output-root data_contract --espnet-work-dir espnet_work_contract --sample-limit 3` | `audit_runs\transfer-fix-20260618-1026\contract_data_fallback.log` | data_contract/processed/complete_text_dataset.tsv<br>espnet_work_contract/data/train/text |  |
| real_espnet_training | PASSED | `docker compose run --rm haidertts python -m scripts.espnet_smoke_train --data-dir espnet_work/data --exp-dir exp/espnet_smoke_tacotron2 --config conf/smoke_tacotron2.yaml --max-iters 2 --ngpu 1` | `audit_runs\transfer-fix-20260618-1026\real_espnet_training.log` | exp/espnet_smoke_tacotron2 |  |
| real_espnet_inference | PASSED | `docker compose run --rm haidertts python -m scripts.espnet_infer --checkpoint exp/espnet_smoke_tacotron2/1epoch.pth --output-dir outputs/espnet_smoke --output-wav outputs/espnet_smoke_inference.wav --text espnet_work/data/test/text --ngpu 1` | `audit_runs\transfer-fix-20260618-1026\real_espnet_inference.log` | outputs/espnet_smoke<br>outputs/espnet_smoke_inference.wav |  |
| contract_training | PASSED | `C:\Users\haydar\AppData\Local\Programs\Python\Python312\python.exe -m scripts.smoke_train --espnet-data-dir espnet_work_contract/data --exp-dir exp/smoke_tacotron2 --max-iters 2` | `audit_runs\transfer-fix-20260618-1026\contract_training.log` | exp/smoke_tacotron2/checkpoint_smoke_2.pth |  |
| contract_inference | PASSED | `C:\Users\haydar\AppData\Local\Programs\Python\Python312\python.exe -m scripts.infer_smoke --checkpoint exp/smoke_tacotron2/checkpoint_smoke_2.pth --text سلام تونس --output outputs/smoke_inference.wav` | `audit_runs\transfer-fix-20260618-1026\contract_inference.log` | outputs/smoke_inference.wav |  |
| model_package | PASSED | `C:\Users\haydar\AppData\Local\Programs\Python\Python312\python.exe -m scripts.package_model --checkpoint exp\espnet_smoke_tacotron2\1epoch.pth --config conf/smoke_tacotron2.yaml --token-list exp\espnet_smoke_tacotron2\tokens.txt --output-dir outputs/model_package --metadata {"sample_limit": 3, "max_iters": 2, "real_checkpoint": true}` | `audit_runs\transfer-fix-20260618-1026\model_package.log` | outputs/model_package/manifest.json<br>outputs/model_package/README.md |  |
| paper_parity_report | PASSED | `C:\Users\haydar\AppData\Local\Programs\Python\Python312\python.exe -m scripts.paper_parity --data-root data_paper --manifest-root data_paper/manifests/phn --espnet-data-dir espnet_work_paper/data_phn --exp-root exp/paper --outputs-root outputs/paper --output-path docs/paper_parity.md` | `audit_runs\transfer-fix-20260618-1026\paper_parity_report.log` | docs/paper_parity.md |  |
| transfer_checkpoint_download | PASSED | `C:\Users\haydar\AppData\Local\Programs\Python\Python312\python.exe -m scripts.download_zenodo_checkpoint --output-dir downloads/pretrained --model tacotron2_ljspeech` | `audit_runs\transfer-fix-20260618-1026\transfer_checkpoint_download.log` | downloads/pretrained |  |
| transfer_checkpoint_audit | PASSED | `docker compose run --rm haidertts python -m scripts.audit_transfer --pretrained-dir downloads/pretrained --load-with-espnet --expected-tts tacotron2` | `audit_runs\transfer-fix-20260618-1026\transfer_checkpoint_audit.log` | downloads/pretrained |  |

## Schemas

- Seed CSV: UTF-8 CSV/TSV with required Tunisian Arabic column `tn`; normalized output is `tunsi_english_data.csv`.
- Scraped metadata: pipe-delimited `audio|term|sentence|term_start|term_end|sen_start|sen_end` rows in `scrapped_tunisian_dataset.txt`.
- Processed metadata: TSV with utterance id, audio path, sample rate, speaker, duration, and normalized target text.
- Split manifests: deterministic `train.tsv`, `dev.tsv`, and `test.tsv` preserving processed metadata columns.
- ESPnet data: Kaldi-style `text`, `wav.scp`, `utt2spk`, and `spk2utt` for each split.
- Model package: checkpoint, config, token list, `manifest.json`, and reload README.

## Notes

- `contract_*` phases are synthetic/offline contract checks and are intentionally labeled separately from real ESPnet phases.
- Derja.Ninja scrape failures, when any individual word fails while the phase still has usable rows, are saved under `data/raw/scraped/failures/` and `data/raw/scraped/scrape_failures.jsonl`.
- The tiny real training run proves the recovered pipeline and checkpoint mechanics only; it is not a natural-sounding TTS model.
