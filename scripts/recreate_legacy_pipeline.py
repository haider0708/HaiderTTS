from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dataset_recreation.constants import ScrappedDatasetConstants
from dataset_recreation.download_audios import download_multiple
from dataset_recreation.generate_tunisian_dataset import tunisian_dataset_generation
from dataset_recreation.scraping import create_driver, scrap_all_pages, scrap_all_pages_parallel, tunisian_words_extraction
from dataset_recreation.split_dataset import split
from espnet_experiments.tools.data_dir_generation import generate_data_dirs
from scripts.prepare_seed_source import normalize_seed_file


@dataclass(frozen=True)
class LegacyRecreationPaths:
    seed_dir: Path
    scraped_dir: Path
    mp3_dir: Path
    processed_dir: Path
    manifest_dir: Path
    espnet_data_dir: Path

    @classmethod
    def from_root(cls, output_root: str | Path, espnet_work_dir: str | Path) -> "LegacyRecreationPaths":
        output_root = Path(output_root)
        espnet_work_dir = Path(espnet_work_dir)
        return cls(
            seed_dir=output_root / "raw" / "seed",
            scraped_dir=output_root / "raw" / "scraped",
            mp3_dir=output_root / "raw" / "mp3",
            processed_dir=output_root / "processed",
            manifest_dir=output_root / "manifests",
            espnet_data_dir=espnet_work_dir / "data",
        )


def reset_generated_outputs(paths: LegacyRecreationPaths) -> None:
    generated_files = [
        paths.scraped_dir / ScrappedDatasetConstants.TEXT_FILE_NAME,
        paths.scraped_dir / "scrape_failures.jsonl",
        paths.mp3_dir / "download_failures.jsonl",
        paths.processed_dir / "complete_text_dataset.tsv",
        paths.processed_dir / "conversion_failures.jsonl",
        paths.manifest_dir / "train.tsv",
        paths.manifest_dir / "dev.tsv",
        paths.manifest_dir / "test.tsv",
    ]
    for split in ("train", "dev", "test"):
        for filename in ("text", "wav.scp", "utt2spk", "spk2utt"):
            generated_files.append(paths.espnet_data_dir / split / filename)
    for path in generated_files:
        if path.exists():
            path.unlink()


def recreate_from_scrape(
    seed_source: str | Path,
    output_root: str | Path = "data",
    espnet_work_dir: str | Path = "espnet_work",
    sample_limit: int | None = None,
    webdriver_path: str | None = None,
    workers: int = 1,
    scrape_workers: int | None = None,
    download_workers: int | None = None,
    process_workers: int | None = None,
) -> LegacyRecreationPaths:
    paths = LegacyRecreationPaths.from_root(output_root, espnet_work_dir)
    for path in (paths.seed_dir, paths.scraped_dir, paths.mp3_dir, paths.processed_dir, paths.manifest_dir):
        path.mkdir(parents=True, exist_ok=True)
    reset_generated_outputs(paths)

    normalize_seed_file(seed_source, paths.seed_dir, limit=sample_limit)
    unique_words = tunisian_words_extraction(paths.seed_dir)
    if sample_limit:
        unique_words = unique_words[:sample_limit]

    workers = max(1, int(workers))
    scrape_workers = max(1, int(scrape_workers or workers))
    download_workers = max(1, int(download_workers or workers))
    process_workers = max(1, int(process_workers or workers))

    if scrape_workers > 1:
        scrap_all_pages_parallel(paths.scraped_dir, unique_words, scrape_workers, webdriver_path=webdriver_path)
    else:
        driver = create_driver(webdriver_path=webdriver_path)
        try:
            scrap_all_pages(paths.scraped_dir, driver, unique_words)
        finally:
            driver.quit()

    scraped_file = paths.scraped_dir / ScrappedDatasetConstants.TEXT_FILE_NAME
    if not scraped_file.exists():
        raise FileNotFoundError(f"No scraped metadata was produced: {scraped_file}")
    scraped_df = pd.read_csv(
        scraped_file,
        sep=ScrappedDatasetConstants.TEXT_FILE_SEP,
        names=ScrappedDatasetConstants.COLUMN_NAMES,
    )
    download_multiple(scraped_df, paths.mp3_dir, workers=download_workers)
    tunisian_dataset_generation(paths.mp3_dir, scraped_df, paths.processed_dir, workers=process_workers)
    split(paths.processed_dir, paths.manifest_dir, "ar")
    generate_data_dirs(paths.manifest_dir, paths.espnet_data_dir)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-source", required=True)
    parser.add_argument("--output-root", default="data")
    parser.add_argument("--espnet-work-dir", default="espnet_work")
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--webdriver-path", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scrape-workers", type=int, default=None)
    parser.add_argument("--download-workers", type=int, default=None)
    parser.add_argument("--process-workers", type=int, default=None)
    args = parser.parse_args()
    paths = recreate_from_scrape(
        seed_source=args.seed_source,
        output_root=args.output_root,
        espnet_work_dir=args.espnet_work_dir,
        sample_limit=args.sample_limit,
        webdriver_path=args.webdriver_path,
        workers=args.workers,
        scrape_workers=args.scrape_workers,
        download_workers=args.download_workers,
        process_workers=args.process_workers,
    )
    print(f"processed_dir={paths.processed_dir}")
    print(f"espnet_data_dir={paths.espnet_data_dir}")


if __name__ == "__main__":
    main()
