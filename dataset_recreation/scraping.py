from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import pathlib
import re
from pathlib import Path
from typing import List, Optional
import unicodedata

import pandas as pd
from tqdm import tqdm

try:
    from loguru import logger
except ImportError:  # pragma: no cover - lightweight fallback
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

try:
    from .constants import (
        DerjaNinjaConstants,
        DrejjaToEnglishDatasetConstants,
        ScrappedDatasetConstants,
    )
except ImportError:  # pragma: no cover - script execution fallback
    from constants import DerjaNinjaConstants, DrejjaToEnglishDatasetConstants, ScrappedDatasetConstants


def _strip_diacritics(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )


def create_driver(webdriver_path: Optional[str] = None, headless: bool = True):
    """Creates and returns a Chrome driver instance
    Returns
    -------
    wd : selenium webdriver
        A Chrome driver instance
    """
    try:
        from selenium import webdriver
    except ImportError as exc:
        raise RuntimeError(
            "selenium is required for scraping. Use the Docker image or install selenium."
        ) from exc

    chrome_options = webdriver.ChromeOptions()
    if headless:
        chrome_options.add_argument('--headless=new')
    chrome_options.add_argument('--no-sandbox')
    chrome_options.add_argument('--disable-dev-shm-usage')
    if webdriver_path:
        service = webdriver.ChromeService(executable_path=webdriver_path)
        return webdriver.Chrome(service=service, options=chrome_options)
    return webdriver.Chrome(options=chrome_options)


def remove_diacritics(words: list) -> List:
    """It removes diacritics from a list arabic words.
    Parameters
    ----------
    words : list
        A list of arabic words with diacritics.
    Returns
    -------
    List:
        List of unique words extracted from the input list without diacritics.

    """
    words_without_diacritics = []
    for word in words:
        after_filter = _strip_diacritics(str(word))
        words_without_diacritics.append(after_filter)
    return list(dict.fromkeys(words_without_diacritics))


def tunisian_words_extraction(drejja_to_english_dir: pathlib.PosixPath) -> List:
    """Extracts a list of unique tunisian words from the dataset Drejja_to_english.
    Parameters
    ----------
    drejja_to_english_dir : pathlib.PosixPath
        The directory containing drejja_to_english dataset.
    Returns
    -------
    List:
        The tunisian unique words extracted from drejja_to_english dataset without diacritics.
    """
    tun_sentences = pd.read_csv(drejja_to_english_dir / DrejjaToEnglishDatasetConstants.METADATA_FILE)[
        DrejjaToEnglishDatasetConstants.TUNISIAN_SENTENCES_COLUMN_NAME].tolist()
    words = sum([i.rstrip(".").split(" ") for i in tun_sentences], [])
    return remove_diacritics(words)


def extract_time_from_js_script(scripts: List):
    """Extracts the start and the end times of the term and the sentence from JS scripts
    Parameters
    ----------
    scripts : List
        A list of JS scripts
    Returns
    -------
    start_term : List
        A list containing the start time for each term
    end_term : List
        A list containing the end time for each term
    start_sen : List
        A list containing the start time for each sentence
    end_sen : List
        A list containing the end time for each sentenc
    """
    start_term, end_term, start_sen, end_sen = [], [], [], []
    for script in scripts:
        time_dict = json.loads(script)
        start_term.append(time_dict[DerjaNinjaConstants.TERM][DerjaNinjaConstants.START_TIME])
        end_term.append(time_dict[DerjaNinjaConstants.TERM][DerjaNinjaConstants.END_TIME])
        start_sen.append(time_dict[DerjaNinjaConstants.SENTENCE][DerjaNinjaConstants.START_TIME])
        end_sen.append(time_dict[DerjaNinjaConstants.SENTENCE][DerjaNinjaConstants.END_TIME])
    return start_term, end_term, start_sen, end_sen


def extract_features(results: List):
    """Extracts the link, term , sentence and JS script from the results elements.
    Parameters
    ----------
    results : List
        A list of WebElements.
    Returns
    -------
    audio : list
        A list of audios links.
    terms : list
        A list of terms.
    sentences : list
        A list of sentences.
    scripts : list
        A list of JS scripts.
    """
    try:
        from selenium.webdriver.common.by import By
    except ImportError as exc:
        raise RuntimeError(
            "selenium is required for scraping. Use the Docker image or install selenium."
        ) from exc

    audios, terms, sentences, scripts = [], [], [], []
    for result in results:
        audios.append(result.find_element(by=By.TAG_NAME, value=DerjaNinjaConstants.AUDIO_ELEMENT_TAG).get_attribute(
            DerjaNinjaConstants.AUDIO_ELEMENT_ATTRIBUTE))
        terms.append(result.find_element(by=By.CLASS_NAME, value=DerjaNinjaConstants.TERM_CLASS_VALUE).text)
        sentence = result.find_element(by=By.CLASS_NAME,
                                       value=DerjaNinjaConstants.SENTENCE_CLASS_VALUE).find_element(by=By.CLASS_NAME,
                                                                                                    value=DerjaNinjaConstants.EXAMPLE_SENTENCE_CLASS_VALUE)
        sentences.append(sentence.text)
        scripts.append(result.find_element(by=By.TAG_NAME, value=DerjaNinjaConstants.JS_SCRIPT_TAG).get_attribute(
            DerjaNinjaConstants.JS_SCRIPT_ATTRIBUTE))
    return audios, terms, sentences, scripts


def write_one_line(data_root: pathlib.PosixPath, audio_link: str, one_line: str) -> bool:
    """Verify if the link exists in the text file, if not it adds it.
    Parameters
    ----------
    data_root : pathlib.PosixPath
        The directory where to save the generated text file.
    audio_link : str
        The link of one audio.
    one_line : str
        The line containing the information corresponding to the audio_link.

    """
    with open(data_root / ScrappedDatasetConstants.TEXT_FILE_NAME, "a+") as f, open(
            data_root / ScrappedDatasetConstants.TEXT_FILE_NAME, "r") as file:
        if not (str(audio_link) in file.read()):
            f.write(one_line + '\n')
            return True
        else:
            logger.info("link exists")
            return False


def scrape_one_page(data_root: pathlib.PosixPath, wd, word: str) -> int:
    """Scrapes one search page and write the information corresponding to one link in text file if it does not exist.
    Parameters
    ----------
    data_root : pathlib.PosixPath
        the path where to save the created text file.
    wd : selenium.webdriver.chrome.webdriver.WebDriver
        A Chrome driver instance.
    word : str
       the tunisian word used for the research.
    """
    try:
        from selenium.webdriver.common.by import By
    except ImportError as exc:
        raise RuntimeError(
            "selenium is required for scraping. Use the Docker image or install selenium."
        ) from exc

    rows = collect_page_rows(wd, word)
    written = 0
    for audio_link, one_result_line in rows:
        if write_one_line(data_root, audio_link, one_result_line):
            written += 1
    return written


def collect_page_rows(wd, word: str) -> list[tuple[str, str]]:
    try:
        from selenium.webdriver.common.by import By
    except ImportError as exc:
        raise RuntimeError(
            "selenium is required for scraping. Use the Docker image or install selenium."
        ) from exc

    wd.implicitly_wait(10)
    wd.get(DerjaNinjaConstants.DERJA_NINJA_LINK[0] + str(word) + DerjaNinjaConstants.DERJA_NINJA_LINK[1])
    results = wd.find_elements(by=By.CLASS_NAME, value=DerjaNinjaConstants.RESULT_ELEMENT_CLASS_VALUE)
    if not results:
        return []
    audios, terms, sentences, scripts = extract_features(results)
    start_term, end_term, start_sen, end_sen = extract_time_from_js_script(scripts)
    rows = []
    for i in range(len(audios)):
        one_result_line = str(audios[i]) + ScrappedDatasetConstants.TEXT_FILE_SEP + str(
            terms[i]) + ScrappedDatasetConstants.TEXT_FILE_SEP + \
                          str(sentences[i]) + ScrappedDatasetConstants.TEXT_FILE_SEP + str(
            start_term[i]) + ScrappedDatasetConstants.TEXT_FILE_SEP + \
                          str(end_term[i]) + ScrappedDatasetConstants.TEXT_FILE_SEP + str(
            start_sen[i]) + ScrappedDatasetConstants.TEXT_FILE_SEP + \
                          str(end_sen[i])
        rows.append((str(audios[i]), one_result_line))
    return rows


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")[:80] or "word"


def _record_scrape_failure(data_root: pathlib.PosixPath, wd, word: str, exc: Exception) -> dict:
    failure_dir = data_root / "failures"
    failure_dir.mkdir(parents=True, exist_ok=True)
    safe_word = _safe_filename(str(word))
    url = DerjaNinjaConstants.DERJA_NINJA_LINK[0] + str(word) + DerjaNinjaConstants.DERJA_NINJA_LINK[1]
    html_path = failure_dir / f"{safe_word}.html"
    screenshot_path = failure_dir / f"{safe_word}.png"
    try:
        html_path.write_text(getattr(wd, "page_source", "")[:200000], encoding="utf-8")
    except Exception as html_exc:  # pragma: no cover - browser-driver dependent
        logger.warning(f"Could not write scrape failure HTML for '{word}': {html_exc}")
    try:
        wd.save_screenshot(str(screenshot_path))
    except Exception as screenshot_exc:  # pragma: no cover - browser-driver dependent
        logger.warning(f"Could not write scrape failure screenshot for '{word}': {screenshot_exc}")
    return {
        "word": str(word),
        "url": url,
        "error": f"{type(exc).__name__}: {exc}",
        "html": str(html_path) if html_path.exists() else "",
        "screenshot": str(screenshot_path) if screenshot_path.exists() else "",
    }


def scrap_all_pages(data_root: pathlib.PosixPath, wd: selenium.webdriver.chrome.webdriver.WebDriver,
                    unique_words: List):
    """Scrapes the search page corresponding to each tunisian word from the list unique_words.
    Parameters
    ----------
    data_root : pathlib.PosixPath
        the path where to save the created text file.
    wd : selenium.webdriver.chrome.webdriver.WebDriver
        A Chrome driver instance.
    unique_words : List
       A list of tunisian words.
    """
    failures = []
    total_written = 0
    failure_log = data_root / "scrape_failures.jsonl"
    for word in tqdm(unique_words):
        try:
            total_written += scrape_one_page(data_root, wd, word)
        except Exception as exc:
            failure = _record_scrape_failure(data_root, wd, word, exc)
            failures.append(failure)
            with failure_log.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(failure, ensure_ascii=False) + "\n")
            logger.warning(f"Failed to scrape word '{word}': {exc}")
    scraped_file = data_root / ScrappedDatasetConstants.TEXT_FILE_NAME
    if total_written == 0 and not scraped_file.exists():
        first_url = ""
        if unique_words:
            first_url = DerjaNinjaConstants.DERJA_NINJA_LINK[0] + str(unique_words[0]) + DerjaNinjaConstants.DERJA_NINJA_LINK[1]
        raise RuntimeError(
            "No Derja.Ninja rows were scraped. "
            f"first_url={first_url}; failures_log={failure_log if failures else ''}"
        )


def _chunk_words(unique_words: List, workers: int) -> list[list]:
    return [list(unique_words[index::workers]) for index in range(workers)]


def _write_scraped_rows(data_root: pathlib.PosixPath, rows: list[tuple[str, str]]) -> int:
    data_root.mkdir(parents=True, exist_ok=True)
    scraped_file = data_root / ScrappedDatasetConstants.TEXT_FILE_NAME
    existing = scraped_file.read_text(encoding="utf-8") if scraped_file.exists() else ""
    seen = set(re.findall(r"^([^|]+)", existing, flags=re.MULTILINE))
    written = 0
    with scraped_file.open("a", encoding="utf-8") as fp:
        for audio_link, one_result_line in rows:
            if audio_link in seen:
                continue
            fp.write(one_result_line + "\n")
            seen.add(audio_link)
            written += 1
    return written


def _scrape_word_chunk(data_root: pathlib.PosixPath, words: list, webdriver_path: str | None):
    wd = create_driver(webdriver_path=webdriver_path)
    rows = []
    failures = []
    try:
        for word in words:
            try:
                rows.extend(collect_page_rows(wd, word))
            except Exception as exc:
                failures.append(_record_scrape_failure(data_root, wd, word, exc))
                logger.warning(f"Failed to scrape word '{word}': {exc}")
    finally:
        wd.quit()
    return rows, failures


def scrap_all_pages_parallel(
    data_root: pathlib.PosixPath,
    unique_words: List,
    workers: int,
    webdriver_path: str | None = None,
) -> int:
    workers = max(1, int(workers))
    if workers == 1:
        wd = create_driver(webdriver_path=webdriver_path)
        try:
            scrap_all_pages(data_root, wd, unique_words)
        finally:
            wd.quit()
        return 0

    chunks = [chunk for chunk in _chunk_words(unique_words, min(workers, len(unique_words) or 1)) if chunk]
    chunk_results = []
    failures = []
    with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
        futures = {
            executor.submit(_scrape_word_chunk, data_root, chunk, webdriver_path): index
            for index, chunk in enumerate(chunks)
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            index = futures[future]
            rows, chunk_failures = future.result()
            chunk_results.append((index, rows))
            failures.extend(chunk_failures)

    all_rows = []
    for _, rows in sorted(chunk_results, key=lambda item: item[0]):
        all_rows.extend(rows)
    total_written = _write_scraped_rows(data_root, all_rows)
    failure_log = data_root / "scrape_failures.jsonl"
    if failures:
        with failure_log.open("a", encoding="utf-8") as fp:
            for failure in failures:
                fp.write(json.dumps(failure, ensure_ascii=False) + "\n")
    scraped_file = data_root / ScrappedDatasetConstants.TEXT_FILE_NAME
    if total_written == 0 and not scraped_file.exists():
        first_url = ""
        if unique_words:
            first_url = DerjaNinjaConstants.DERJA_NINJA_LINK[0] + str(unique_words[0]) + DerjaNinjaConstants.DERJA_NINJA_LINK[1]
        raise RuntimeError(
            "No Derja.Ninja rows were scraped. "
            f"first_url={first_url}; failures_log={failure_log if failures else ''}"
        )
    return total_written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drejja-to-english-metadata-file-path", "-d", required=True, type=str)
    parser.add_argument("--save-data-directory-path", "-s", required=True, type=str)
    parser.add_argument("--webdriver-path", default=None, type=str)
    parser.add_argument("--limit", default=None, type=int)
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    data_root = Path(args.save_data_directory_path)
    data_root.mkdir(parents=True, exist_ok=True)
    drejja_to_english_dir = Path(args.drejja_to_english_metadata_file_path)
    web_driver = create_driver(webdriver_path=args.webdriver_path)
    unique_words = tunisian_words_extraction(drejja_to_english_dir)
    if args.limit:
        unique_words = unique_words[: args.limit]
    if args.workers > 1:
        web_driver.quit()
        scrap_all_pages_parallel(data_root, unique_words, args.workers, webdriver_path=args.webdriver_path)
    else:
        scrap_all_pages(data_root, web_driver, unique_words)


if __name__ == "__main__":
    main()
