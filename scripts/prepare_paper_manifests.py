from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd

from dataset_recreation import arabic_to_phonemes
from dataset_recreation.arabic_to_buckwalter import dataset_conversion
from dataset_recreation.constants import MetaDataConstants
from dataset_recreation.split_dataset import split
from espnet_experiments.tools.data_dir_generation import generate_data_dirs


VALID_ALPHABETS = ("ar", "bw", "phn")


def _normalize_alphabets(alphabets: Iterable[str]) -> tuple[str, ...]:
    normalized = tuple(alphabets)
    unknown = sorted(set(normalized) - set(VALID_ALPHABETS))
    if unknown:
        raise ValueError(f"Unknown alphabet(s): {unknown}. Valid values: {VALID_ALPHABETS}")
    return normalized


def ensure_buckwalter_dataset(processed_dir: Path) -> Path:
    output = processed_dir / MetaDataConstants.TSV_FILE_NAME_BW
    if output.exists() and output.stat().st_size > 0:
        return output
    df = pd.read_csv(processed_dir / MetaDataConstants.TSV_FILE_NAME_AR, sep=MetaDataConstants.FILE_SEPARATOR)
    dataset_conversion(processed_dir, df)
    return output


def ensure_phoneme_dataset(processed_dir: Path) -> Path:
    output = processed_dir / MetaDataConstants.TSV_FILE_NAME_PHN
    if output.exists() and output.stat().st_size > 0:
        return output
    arabic_to_phonemes.dataset_text_conversion(processed_dir)
    return output


def prepare_paper_manifests(
    processed_dir: str | Path = "data_paper/processed",
    manifest_root: str | Path = "data_paper/manifests",
    espnet_work_dir: str | Path = "espnet_work_paper",
    alphabets: Iterable[str] = VALID_ALPHABETS,
) -> dict[str, Path]:
    processed_dir = Path(processed_dir)
    manifest_root = Path(manifest_root)
    espnet_work_dir = Path(espnet_work_dir)
    normalized = _normalize_alphabets(alphabets)
    if not (processed_dir / MetaDataConstants.TSV_FILE_NAME_AR).exists():
        raise FileNotFoundError(f"Missing paper processed TSV: {processed_dir / MetaDataConstants.TSV_FILE_NAME_AR}")
    outputs: dict[str, Path] = {}
    if "bw" in normalized:
        ensure_buckwalter_dataset(processed_dir)
    if "phn" in normalized:
        ensure_phoneme_dataset(processed_dir)

    # Preserve the legacy artifact contract: train/dev/test live beside
    # complete_text_dataset.tsv for the Arabic text path.
    split(processed_dir, processed_dir, "ar")
    outputs["legacy_split_dir"] = processed_dir

    for alphabet in normalized:
        alphabet_manifest_dir = manifest_root / alphabet
        alphabet_espnet_data_dir = espnet_work_dir / f"data_{alphabet}"
        split(processed_dir, alphabet_manifest_dir, alphabet)
        generate_data_dirs(alphabet_manifest_dir, alphabet_espnet_data_dir)
        outputs[f"{alphabet}_manifest_dir"] = alphabet_manifest_dir
        outputs[f"{alphabet}_espnet_data_dir"] = alphabet_espnet_data_dir
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default="data_paper/processed")
    parser.add_argument("--manifest-root", default="data_paper/manifests")
    parser.add_argument("--espnet-work-dir", default="espnet_work_paper")
    parser.add_argument("--alphabets", default="ar,bw,phn")
    args = parser.parse_args()
    outputs = prepare_paper_manifests(
        processed_dir=args.processed_dir,
        manifest_root=args.manifest_root,
        espnet_work_dir=args.espnet_work_dir,
        alphabets=tuple(part.strip() for part in args.alphabets.split(",") if part.strip()),
    )
    for key, value in outputs.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
