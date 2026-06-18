from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

from scripts.prepare_seed_source import normalize_seed_file


DEFAULT_REPO_ID = "achermiti/derja"
DEFAULT_FILENAME = "tunsi_english_data.csv"


DownloadFn = Callable[[str, str, str], str]


def _hf_download(repo_id: str, filename: str, repo_type: str) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to fetch the replacement seed source. "
            "Install requirements or use the Docker image."
        ) from exc
    return hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type)


def fetch_seed_source(
    output_dir: str | Path = "downloads/seed",
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
    download_fn: DownloadFn = _hf_download,
) -> Path:
    downloaded_path = Path(download_fn(repo_id, filename, "dataset"))
    return normalize_seed_file(downloaded_path, output_dir, source_column="tn")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="downloads/seed")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--filename", default=DEFAULT_FILENAME)
    args = parser.parse_args()
    print(fetch_seed_source(args.output_dir, args.repo_id, args.filename))


if __name__ == "__main__":
    main()
