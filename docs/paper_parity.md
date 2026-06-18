# HaiderTTS Paper-Parity Acceptance Contract

Generated: 2026-06-18T10:31:58+00:00

This report maps the LREC-COLING 2024 paper claims to local reproducible artifacts. It is stricter than the tiny ESPnet smoke audit: smoke proves mechanics, while this document tracks paper reproduction.

## Paper Claim Map

| phase | paper_target | repo_artifact |
| --- | --- | --- |
| Source | Derja.Ninja dictionary data under CC-BY-SA 4.0 | downloads/seed/tunsi_english_data.csv and data_paper/raw/scraped/ |
| Corpus | 1493 | data_paper/processed/complete_text_dataset.tsv row count |
| Corpus | 10832 seconds | sum(duration) in complete_text_dataset.tsv |
| Split | train/dev/test = 1384/65/44 | data_paper/manifests/phn/{train,dev,test}.tsv |
| Text | Buckwalter then phoneme conversion with sil boundaries | complete_text_dataset_buckwalter.tsv and complete_text_dataset_phonemes.tsv |
| Acoustic | Tacotron2 from scratch: r=5, bce_pos_weight=20, lr=5e-4, 250 epochs, 44.1kHz | conf/paper_tacotron2_from_scratch_6gb.yaml |
| Transfer | Tacotron2 English LJSpeech transfer: r=3, bce_pos_weight=20, lr=1e-3, 120 epochs, 22.05kHz | conf/paper_tacotron2_transfer_english_6gb.yaml |
| Vocoder | Parallel WaveGAN selected after comparing MelGAN, HiFi-GAN, and Parallel WaveGAN | conf/paper_parallel_wavegan_6gb.yaml and outputs/paper/vocoder/ |
| Evaluation | MCD/WER/CER targets: {'ground_truth': {'wer': 34.4, 'cer': 9.21}, 'from_scratch': {'mcd': 5.95, 'wer': 40.0, 'cer': 11.04}, 'transfer_english': {'mcd': 5.53, 'wer': 35.0, 'cer': 9.41}, 'transfer_arabic': {'mcd': 6.86, 'wer': 43.6, 'cer': 15.6}, 'transfer_french': {'mcd': 10.43, 'wer': 76.0, 'cer': 40.6}} | outputs/paper/evaluation/evaluation_report.json |
| Evaluation | MOS targets: {'ground_truth': {'mos': 4.78}, 'from_scratch': {'mos': 2.86}, 'transfer_english': {'mos': 3.88}}; MOS is manual only | outputs/paper/evaluation/mos_listening_set.tsv |

## Current Artifact Status

| artifact | path | status |
| --- | --- | --- |
| complete_text_dataset.tsv | data_paper\processed\complete_text_dataset.tsv | EXISTS |
| complete_text_dataset_buckwalter.tsv | data_paper\processed\complete_text_dataset_buckwalter.tsv | EXISTS |
| complete_text_dataset_phonemes.tsv | data_paper\processed\complete_text_dataset_phonemes.tsv | EXISTS |
| phoneme train.tsv | data_paper\manifests\phn\train.tsv | EXISTS |
| ESPnet phoneme text | espnet_work_paper\data_phn\train\text | EXISTS |
| from-scratch checkpoint | exp\paper\from_scratch | EMPTY_DIR |
| tiny from-scratch verification checkpoint | exp\paper\from_scratch_tiny_verify\1epoch.pth | EXISTS |
| English transfer checkpoint | exp\paper\transfer_english | EMPTY_DIR |
| tiny English transfer verification checkpoint | exp\paper\transfer_english_tacotron2_tiny_verify\1epoch.pth | EXISTS |
| Parallel WaveGAN vocoder | exp\paper\parallel_wavegan | MISSING |
| paper inference WAVs | outputs\paper\inference | MISSING |
| tiny acoustic-only verification WAV | outputs\paper\tiny_verify_inference.wav | EXISTS |
| paper evaluation report | outputs\paper\evaluation\evaluation_report.json | EXISTS |
| English transfer probe failure log | outputs\paper\transfer_english_tiny_probe_failure.log | EXISTS |

## Known Gaps And Blockers

| phase | status | evidence | next_action |
| --- | --- | --- | --- |
| English transfer checkpoint load | RESOLVED_TINY_VERIFY | exp\paper\transfer_english_tacotron2_tiny_verify\1epoch.pth | Run full train-paper-transfer-english on the full paper corpus. |
| Parallel WaveGAN | NOT_RUN | exp\paper\parallel_wavegan | Create PWG dump features and run train-paper-vocoder. |
| Paper vocoder inference | WAITING | outputs\paper\inference | Run infer-paper after transfer and vocoder checkpoints exist. |

## Observed Corpus Stats

```json
{
  "total_segments": 5,
  "total_duration_seconds": 67.55,
  "mean_clip_duration": 13.51,
  "min_clip_duration": 12.12,
  "max_clip_duration": 16.1,
  "total_words": 94,
  "distinct_words": 31,
  "total_characters": 396,
  "sample_rates": {
    "44100": 3,
    "48000": 2
  },
  "speakers": {
    "SP1": 5
  },
  "missing_audio_paths": 0,
  "rows_with_digits": 0,
  "rows_with_problematic_chars": 0,
  "rows_without_arabic_diacritics": 5
}
```

## Paper Target Comparison

```json
{
  "total_segments": {
    "status": "MISMATCH",
    "observed": 5,
    "target": 1493,
    "note": ""
  },
  "total_duration_seconds": {
    "status": "MISMATCH",
    "observed": 67.55,
    "target": 10832,
    "note": "120 second tolerance allows small trim/download drift."
  },
  "mean_clip_duration": {
    "status": "WARN",
    "observed": 13.51,
    "target": 7.24,
    "note": ""
  },
  "sample_rate": {
    "status": "WARN",
    "observed": {
      "44100": 3,
      "48000": 2
    },
    "target": {
      "44100": 1493
    },
    "note": "Paper final corpus is 44.1kHz; 48kHz rows should be reviewed or resampled for paper parity."
  },
  "speaker": {
    "status": "PASS",
    "observed": {
      "SP1": 5
    },
    "target": "one male speaker",
    "note": ""
  },
  "text_cleaning_review": {
    "status": "WARN",
    "observed": {
      "rows_with_digits": 0,
      "rows_with_problematic_chars": 0,
      "rows_without_arabic_diacritics": 5
    },
    "target": "manual number normalization, problematic-char rejection, and diacritization review",
    "note": ""
  }
}
```

## Manual Review Manifest

- Path: `data_paper\manual_review\paper_manual_review.jsonl`
- Purpose: rows needing the manual correction/diacritization review described by the paper.

## Evaluation Targets

```json
{
  "objective": {
    "ground_truth": {
      "wer": 34.4,
      "cer": 9.21
    },
    "from_scratch": {
      "mcd": 5.95,
      "wer": 40.0,
      "cer": 11.04
    },
    "transfer_english": {
      "mcd": 5.53,
      "wer": 35.0,
      "cer": 9.41
    },
    "transfer_arabic": {
      "mcd": 6.86,
      "wer": 43.6,
      "cer": 15.6
    },
    "transfer_french": {
      "mcd": 10.43,
      "wer": 76.0,
      "cer": 40.6
    }
  },
  "subjective": {
    "ground_truth": {
      "mos": 4.78
    },
    "from_scratch": {
      "mos": 2.86
    },
    "transfer_english": {
      "mos": 3.88
    }
  },
  "mos_policy": "Manual listening only; never synthesize or infer MOS scores automatically."
}
```
