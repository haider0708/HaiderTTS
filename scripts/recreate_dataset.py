from __future__ import annotations

import argparse
import math
import wave
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dataset_recreation.constants import MetaDataConstants, ScrappedDatasetConstants
from dataset_recreation.generate_tunisian_dataset import clean_text
from dataset_recreation.split_dataset import split
from espnet_experiments.tools.data_dir_generation import generate_data_dirs
from scripts.prepare_seed_source import normalize_seed_file


SAMPLE_RATE = 44100


@dataclass(frozen=True)
class RecreatedArtifacts:
    seed_csv: Path
    scraped_txt: Path
    processed_tsv: Path
    manifest_dir: Path
    train_text: Path


def _write_tone(path: Path, sample_rate: int = SAMPLE_RATE, seconds: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(sample_rate * seconds)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        for index in range(frames):
            sample = int(16000 * math.sin(2 * math.pi * 220 * index / sample_rate))
            wav.writeframesraw(sample.to_bytes(2, byteorder="little", signed=True))


def _metadata_duration(index: int) -> float:
    if index == 0:
        return 421.0
    if index == 1:
        return 601.0
    return 1.0


def recreate_synthetic_dataset(
    seed_source: str | Path,
    output_root: str | Path = "data",
    espnet_work_dir: str | Path = "espnet_work",
    sample_limit: int = 10,
) -> RecreatedArtifacts:
    output_root = Path(output_root)
    espnet_work_dir = Path(espnet_work_dir)
    seed_dir = output_root / "raw" / "seed"
    scraped_dir = output_root / "raw" / "scraped"
    processed_dir = output_root / "processed"
    manifest_dir = output_root / "manifests"
    wav_dir = processed_dir / "wav"

    seed_csv = normalize_seed_file(seed_source, seed_dir, limit=sample_limit)
    seed_df = pd.read_csv(seed_csv)
    if len(seed_df) < 3:
        raise ValueError("At least 3 seed rows are required for train/dev/test smoke data")

    scraped_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    scraped_txt = scraped_dir / ScrappedDatasetConstants.TEXT_FILE_NAME

    scraped_rows: list[str] = []
    metadata_rows: list[dict[str, object]] = []
    for index, row in seed_df.reset_index(drop=True).iterrows():
        utt_id = f"smoke_{index + 1:05d}"
        text = clean_text(str(row["tn"]))
        wav_path = wav_dir / f"{utt_id}.wav"
        _write_tone(wav_path)
        scraped_rows.append(
            ScrappedDatasetConstants.TEXT_FILE_SEP.join(
                [
                    f"synthetic://{utt_id}.mp3",
                    text,
                    text,
                    "0.0",
                    "0.1",
                    "0.0",
                    "0.1",
                ]
            )
        )
        metadata_rows.append(
            {
                MetaDataConstants.SEGMENT_ID_COLUMN_NAME: utt_id,
                MetaDataConstants.AUDIO_PATH_COLUMN_NAME: str(wav_path.resolve()),
                MetaDataConstants.SAMPLE_RATE_COLUMN_NAME: SAMPLE_RATE,
                MetaDataConstants.SPEAKER_COLUMN_NAME: MetaDataConstants.SPEAKER,
                MetaDataConstants.DURATION_COLUMN_NAME: _metadata_duration(index),
                MetaDataConstants.TARGET_TEXT_COLUMN_NAME: text,
            }
        )

    scraped_txt.write_text("\n".join(scraped_rows) + "\n", encoding="utf-8")
    processed_tsv = processed_dir / MetaDataConstants.TSV_FILE_NAME_AR
    pd.DataFrame(metadata_rows).to_csv(processed_tsv, sep=MetaDataConstants.FILE_SEPARATOR)
    split(processed_dir, manifest_dir, "ar")
    generate_data_dirs(manifest_dir, espnet_work_dir / "data")

    return RecreatedArtifacts(
        seed_csv=seed_csv,
        scraped_txt=scraped_txt,
        processed_tsv=processed_tsv,
        manifest_dir=manifest_dir,
        train_text=espnet_work_dir / "data" / "train" / "text",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-source", required=True)
    parser.add_argument("--output-root", default="data")
    parser.add_argument("--espnet-work-dir", default="espnet_work")
    parser.add_argument("--sample-limit", type=int, default=10)
    args = parser.parse_args()
    artifacts = recreate_synthetic_dataset(
        seed_source=args.seed_source,
        output_root=args.output_root,
        espnet_work_dir=args.espnet_work_dir,
        sample_limit=args.sample_limit,
    )
    print(f"processed_tsv={artifacts.processed_tsv}")
    print(f"train_text={artifacts.train_text}")


if __name__ == "__main__":
    main()
