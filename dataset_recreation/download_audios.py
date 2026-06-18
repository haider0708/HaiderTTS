import os
from os.path import exists
import time
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import pathlib
import pandas as pd
import requests
from pathlib import Path
from tqdm import tqdm

try:
    from loguru import logger
except ImportError:  # pragma: no cover - lightweight fallback
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

try:
    from .constants import ScrappedDatasetConstants
except ImportError:  # pragma: no cover - script execution fallback
    from constants import ScrappedDatasetConstants


def download(url: str, filename: str, save_dir) -> Path:
    """Downloads one audio file
    Parameters
    ----------
    url: str
        The link of the audio file
    filename: str
        The audio filename
    save_dir: pathlib.PosixPath
        The path where to save the downloaded audios

    """
    headers = {
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/99.0.4844.51 Safari/537.36"}

    file_path = save_dir / filename
    request = requests.get(url, stream=True, headers=headers, timeout=30)
    if request.ok:
        with open(file_path, 'wb') as f:
            for chunk in request.iter_content(chunk_size=1024 * 8):
                if chunk:
                    f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
        return file_path
    raise RuntimeError(
        "Download failed for {}: status code {}\n{}".format(url, request.status_code, request.text[:1000])
    )


def _download_one(df: pd.DataFrame, save_dir: pathlib.PosixPath, segment: int):
    video_name = df[ScrappedDatasetConstants.COLUMN_NAMES[0]][segment]
    name = video_name.split('/')[-1]
    video_path = Path(save_dir) / name
    if exists(str(video_path)):
        logger.warning("File: {} alredy exists. Skipping download".format(video_name))
        return video_path, None
    try:
        return download(video_name, name, save_dir), None
    except Exception as exc:
        return None, {"name": name, "url": video_name, "error": f"{type(exc).__name__}: {exc}"}


def download_multiple(df: pd.DataFrame, save_dir: pathlib.PosixPath, workers: int = 1):
    """Downloads multiple audio files and skip the existing ones
    Parameters
    ----------
    df: pd.DataFrame
        The dataframe with the data and labels from the tsv file containing metadata.
    save_dir: pathlib.PosixPath
        The path where to save the downloaded audios

    """
    failures = []
    downloaded = []
    workers = max(1, int(workers))
    if workers == 1:
        iterator = ((_download_one(df, save_dir, segment), segment) for segment in df.index)
        for (path, failure), _ in tqdm(iterator, total=len(df.index)):
            if failure:
                failures.append(failure)
                logger.error("Could not download file: {} at {}: {}".format(failure["name"], failure["url"], failure["error"]))
            elif path:
                downloaded.append(path)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_download_one, df, save_dir, segment): segment for segment in df.index}
            results = []
            for future in tqdm(as_completed(futures), total=len(futures)):
                results.append((futures[future], future.result()))
        for _, (path, failure) in sorted(results, key=lambda item: item[0]):
            if failure:
                failures.append(failure)
                logger.error("Could not download file: {} at {}: {}".format(failure["name"], failure["url"], failure["error"]))
            elif path:
                downloaded.append(path)
    if failures:
        failure_path = save_dir / "download_failures.jsonl"
        with failure_path.open("w", encoding="utf-8") as fp:
            for failure in failures:
                fp.write(json.dumps(failure, ensure_ascii=False) + "\n")
        raise RuntimeError(f"{len(failures)} audio downloads failed. Details: {failure_path}")
    if not downloaded:
        raise RuntimeError("No audio files were downloaded from scraped metadata.")
    return downloaded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--txt-file-path", "-txt", required=True, type=str)
    parser.add_argument("--save-data-directory-path", "-s", required=True, type=str)
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    dataset_path = Path(args.txt_file_path)
    data_root = Path(args.save_data_directory_path)
    data_root.mkdir(parents=True, exist_ok=True)
    txt_file = dataset_path
    if dataset_path.is_dir():
        txt_file = dataset_path / ScrappedDatasetConstants.TEXT_FILE_NAME
    df = pd.read_csv(txt_file, sep=ScrappedDatasetConstants.TEXT_FILE_SEP,
                     names=ScrappedDatasetConstants.COLUMN_NAMES)
    download_multiple(df, data_root, workers=args.workers)


if __name__ == "__main__":
    main()
