IMAGE ?= haidertts:legacy
PYTHON ?= python
SAMPLE_LIMIT ?= 10
MAX_ITERS ?= 2
SEED_SOURCE ?= tests/fixtures/seed_source.csv
DATA_DIR ?= data
ESPNET_WORK_DIR ?= espnet_work
EXP_DIR ?= exp/smoke_tacotron2
OUTPUT_WAV ?= outputs/smoke_inference.wav
SMOKE_TEXT ?= سلام تونس
CHECKPOINT ?= $(EXP_DIR)/checkpoint_smoke_$(MAX_ITERS).pth
REAL_EXP_DIR ?= exp/espnet_smoke_tacotron2
REAL_CHECKPOINT ?= $(REAL_EXP_DIR)/1epoch.pth
REAL_OUTPUT_DIR ?= outputs/espnet_smoke
REAL_OUTPUT_WAV ?= outputs/espnet_smoke_inference.wav
TOKEN_LIST ?= $(REAL_EXP_DIR)/tokens.txt
PAPER_DATA_DIR ?= data_paper
PAPER_ESPNET_WORK_DIR ?= espnet_work_paper
PAPER_EXP_ROOT ?= exp/paper
PAPER_OUTPUT_DIR ?= outputs/paper
PAPER_SAMPLE_LIMIT ?=
PAPER_WORKERS ?= 1
PAPER_SCRAPE_WORKERS ?=
PAPER_DOWNLOAD_WORKERS ?=
PAPER_PROCESS_WORKERS ?=
PAPER_NGPU ?= 1
PAPER_MAX_EPOCH ?=
PAPER_ITERS_PER_EPOCH ?=
PAPER_BATCH_BINS ?=
PAPER_FROM_SCRATCH_EXP ?= $(PAPER_EXP_ROOT)/from_scratch
PAPER_TRANSFER_EXP ?= $(PAPER_EXP_ROOT)/transfer_english
PAPER_VOCODER_EXP ?= $(PAPER_EXP_ROOT)/parallel_wavegan
PAPER_FROM_SCRATCH_CHECKPOINT ?= $(PAPER_FROM_SCRATCH_EXP)/checkpoint.pth
PAPER_TRANSFER_CHECKPOINT ?= $(PAPER_TRANSFER_EXP)/checkpoint.pth
PAPER_VOCODER_CHECKPOINT ?= $(PAPER_VOCODER_EXP)/checkpoint.pkl
PAPER_TRANSFER_CONFIG ?= $(PAPER_TRANSFER_EXP)/config.yaml
PAPER_HYP_TEXT ?=
PAPER_SAMPLE_LIMIT_ARG = $(if $(PAPER_SAMPLE_LIMIT),--sample-limit "$(PAPER_SAMPLE_LIMIT)",)
PAPER_SCRAPE_WORKERS_ARG = $(if $(PAPER_SCRAPE_WORKERS),--scrape-workers "$(PAPER_SCRAPE_WORKERS)",)
PAPER_DOWNLOAD_WORKERS_ARG = $(if $(PAPER_DOWNLOAD_WORKERS),--download-workers "$(PAPER_DOWNLOAD_WORKERS)",)
PAPER_PROCESS_WORKERS_ARG = $(if $(PAPER_PROCESS_WORKERS),--process-workers "$(PAPER_PROCESS_WORKERS)",)
PAPER_MAX_EPOCH_ARG = $(if $(PAPER_MAX_EPOCH),--max-epoch "$(PAPER_MAX_EPOCH)",)
PAPER_ITERS_ARG = $(if $(PAPER_ITERS_PER_EPOCH),--num-iters-per-epoch "$(PAPER_ITERS_PER_EPOCH)",)
PAPER_BATCH_BINS_ARG = $(if $(PAPER_BATCH_BINS),--batch-bins "$(PAPER_BATCH_BINS)",)
PAPER_HYP_TEXT_ARG = $(if $(PAPER_HYP_TEXT),--hypothesis-text "$(PAPER_HYP_TEXT)",)

.PHONY: docker-build shell gpu-check audit-docker fetch-seed fetch-seed-local recreate-data recreate-data-local recreate-data-real audit-data-real contract-smoke contract-smoke-local smoke-train smoke-train-local infer infer-local e2e-smoke e2e-smoke-local train-real-smoke infer-real-smoke package-model full-audit test download-pretrained audit-transfer recreate-paper-data prepare-paper-manifests audit-paper-data train-paper-from-scratch train-paper-transfer-english train-paper-vocoder infer-paper evaluate-paper package-paper-model paper-parity-report

docker-build:
	docker compose build haidertts

shell:
	docker compose run --rm haidertts bash

gpu-check:
	docker compose run --rm haidertts bash -lc "nvidia-smi && python -m scripts.check_runtime --require-cuda --require-espnet"

audit-docker: docker-build
	docker compose run --rm haidertts bash -lc "python -m scripts.check_runtime --require-cuda --require-espnet && python -m espnet2.bin.tts_train --help | head -n 5"

fetch-seed:
	docker compose run --rm haidertts python -m scripts.fetch_seed_source --output-dir downloads/seed

fetch-seed-local:
	$(PYTHON) -m scripts.fetch_seed_source --output-dir downloads/seed

recreate-data:
	docker compose run --rm haidertts python -m scripts.recreate_dataset --seed-source "$(SEED_SOURCE)" --output-root "$(DATA_DIR)" --espnet-work-dir "$(ESPNET_WORK_DIR)" --sample-limit "$(SAMPLE_LIMIT)"

recreate-data-local:
	$(PYTHON) -m scripts.recreate_dataset --seed-source "$(SEED_SOURCE)" --output-root "$(DATA_DIR)" --espnet-work-dir "$(ESPNET_WORK_DIR)" --sample-limit "$(SAMPLE_LIMIT)"

recreate-data-real:
	docker compose run --rm haidertts python -m scripts.recreate_legacy_pipeline --seed-source "downloads/seed/tunsi_english_data.csv" --output-root "$(DATA_DIR)" --espnet-work-dir "$(ESPNET_WORK_DIR)" --sample-limit "$(SAMPLE_LIMIT)"

audit-data-real: fetch-seed recreate-data-real

smoke-train:
	docker compose run --rm haidertts python -m scripts.smoke_train --espnet-data-dir "$(ESPNET_WORK_DIR)/data" --exp-dir "$(EXP_DIR)" --max-iters "$(MAX_ITERS)"

smoke-train-local:
	$(PYTHON) -m scripts.smoke_train --espnet-data-dir "$(ESPNET_WORK_DIR)/data" --exp-dir "$(EXP_DIR)" --max-iters "$(MAX_ITERS)"

infer:
	docker compose run --rm haidertts python -m scripts.infer_smoke --checkpoint "$(CHECKPOINT)" --text "$(SMOKE_TEXT)" --output "$(OUTPUT_WAV)"

infer-local:
	$(PYTHON) -m scripts.infer_smoke --checkpoint "$(CHECKPOINT)" --text "$(SMOKE_TEXT)" --output "$(OUTPUT_WAV)"

contract-smoke: recreate-data smoke-train infer

contract-smoke-local: recreate-data-local smoke-train-local infer-local

e2e-smoke: contract-smoke

e2e-smoke-local: contract-smoke-local

train-real-smoke:
	docker compose run --rm haidertts python -m scripts.espnet_smoke_train --data-dir "$(ESPNET_WORK_DIR)/data" --exp-dir "$(REAL_EXP_DIR)" --config conf/smoke_tacotron2.yaml --max-iters "$(MAX_ITERS)" --ngpu 1

infer-real-smoke:
	docker compose run --rm haidertts python -m scripts.espnet_infer --checkpoint "$(REAL_CHECKPOINT)" --output-dir "$(REAL_OUTPUT_DIR)" --output-wav "$(REAL_OUTPUT_WAV)" --text "$(ESPNET_WORK_DIR)/data/test/text" --ngpu 1

package-model:
	docker compose run --rm haidertts python -m scripts.package_model --checkpoint "$(REAL_CHECKPOINT)" --config conf/smoke_tacotron2.yaml --token-list "$(TOKEN_LIST)" --output-dir outputs/model_package --metadata "{\"recipe\":\"espnet_smoke_tacotron2\",\"sample_limit\":$(SAMPLE_LIMIT),\"max_iters\":$(MAX_ITERS)}"

full-audit:
	$(PYTHON) -m scripts.audit_pipeline --sample-limit "$(SAMPLE_LIMIT)" --max-iters "$(MAX_ITERS)"

test:
	$(PYTHON) -m pytest tests -q

download-pretrained:
	docker compose run --rm haidertts python -m scripts.download_zenodo_checkpoint --output-dir downloads/pretrained --model tacotron2_ljspeech

audit-transfer: download-pretrained
	docker compose run --rm haidertts python -m scripts.audit_transfer --pretrained-dir downloads/pretrained --load-with-espnet --expected-tts tacotron2

recreate-paper-data: fetch-seed
	docker compose run --rm haidertts python -m scripts.recreate_legacy_pipeline --seed-source "downloads/seed/tunsi_english_data.csv" --output-root "$(PAPER_DATA_DIR)" --espnet-work-dir "$(PAPER_ESPNET_WORK_DIR)" --workers "$(PAPER_WORKERS)" $(PAPER_SAMPLE_LIMIT_ARG) $(PAPER_SCRAPE_WORKERS_ARG) $(PAPER_DOWNLOAD_WORKERS_ARG) $(PAPER_PROCESS_WORKERS_ARG)

prepare-paper-manifests:
	docker compose run --rm haidertts python -m scripts.prepare_paper_manifests --processed-dir "$(PAPER_DATA_DIR)/processed" --manifest-root "$(PAPER_DATA_DIR)/manifests" --espnet-work-dir "$(PAPER_ESPNET_WORK_DIR)" --alphabets ar,bw,phn

audit-paper-data:
	docker compose run --rm haidertts python -m scripts.paper_parity --data-root "$(PAPER_DATA_DIR)" --manifest-root "$(PAPER_DATA_DIR)/manifests/phn" --espnet-data-dir "$(PAPER_ESPNET_WORK_DIR)/data_phn" --exp-root "$(PAPER_EXP_ROOT)" --outputs-root "$(PAPER_OUTPUT_DIR)" --output-path docs/paper_parity.md

train-paper-from-scratch:
	docker compose run --rm haidertts python -m scripts.espnet_paper_train --profile from_scratch --data-dir "$(PAPER_ESPNET_WORK_DIR)/data_phn" --exp-dir "$(PAPER_FROM_SCRATCH_EXP)" --ngpu "$(PAPER_NGPU)" $(PAPER_MAX_EPOCH_ARG) $(PAPER_ITERS_ARG) $(PAPER_BATCH_BINS_ARG)

train-paper-transfer-english: audit-transfer
	docker compose run --rm haidertts python -m scripts.espnet_paper_train --profile transfer_english --data-dir "$(PAPER_ESPNET_WORK_DIR)/data_phn" --exp-dir "$(PAPER_TRANSFER_EXP)" --pretrained-dir downloads/pretrained/extracted --ngpu "$(PAPER_NGPU)" $(PAPER_MAX_EPOCH_ARG) $(PAPER_ITERS_ARG) $(PAPER_BATCH_BINS_ARG)

train-paper-vocoder:
	docker compose run --rm haidertts python -m scripts.paper_vocoder --config conf/paper_parallel_wavegan_6gb.yaml --train-dumpdir dump/paper/vocoder/train/raw --dev-dumpdir dump/paper/vocoder/dev/raw --outdir "$(PAPER_VOCODER_EXP)"

infer-paper:
	docker compose run --rm haidertts python -m scripts.paper_infer --checkpoint "$(PAPER_TRANSFER_CHECKPOINT)" --train-config "$(PAPER_TRANSFER_CONFIG)" --text "$(PAPER_ESPNET_WORK_DIR)/data_phn/test/text" --output-dir "$(PAPER_OUTPUT_DIR)/inference" --output-wav "$(PAPER_OUTPUT_DIR)/paper_inference.wav" --vocoder-checkpoint "$(PAPER_VOCODER_CHECKPOINT)" --vocoder-config conf/paper_parallel_wavegan_6gb.yaml --ngpu "$(PAPER_NGPU)" --require-vocoder

evaluate-paper:
	docker compose run --rm haidertts python -m scripts.evaluate_paper --reference-text "$(PAPER_ESPNET_WORK_DIR)/data_phn/test/text" $(PAPER_HYP_TEXT_ARG) --output-dir "$(PAPER_OUTPUT_DIR)/evaluation" --mos-test-text "$(PAPER_ESPNET_WORK_DIR)/data_phn/test/text"

package-paper-model:
	docker compose run --rm haidertts python -m scripts.package_paper_model --output-dir "$(PAPER_OUTPUT_DIR)/model_package" --from-scratch-checkpoint "$(PAPER_FROM_SCRATCH_CHECKPOINT)" --transfer-english-checkpoint "$(PAPER_TRANSFER_CHECKPOINT)" --vocoder-checkpoint "$(PAPER_VOCODER_CHECKPOINT)" --config "$(PAPER_TRANSFER_CONFIG)" --token-list "$(PAPER_TRANSFER_EXP)/tokens.txt" --evaluation-report "$(PAPER_OUTPUT_DIR)/evaluation/evaluation_report.json" --metadata "{\"paper_mode\":true,\"gpu\":\"GTX 1660 Super 6GB\"}"

paper-parity-report: audit-paper-data
