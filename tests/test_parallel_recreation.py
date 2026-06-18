import inspect
from pathlib import Path

import pandas as pd

from dataset_recreation.constants import MetaDataConstants, ScrappedDatasetConstants


def test_scrap_all_pages_parallel_uses_one_driver_per_worker(tmp_path, monkeypatch):
    from dataset_recreation import scraping

    created = []

    class FakeDriver:
        def __init__(self, index):
            self.index = index
            self.quit_called = False

        def quit(self):
            self.quit_called = True

    def fake_create_driver(webdriver_path=None):
        driver = FakeDriver(len(created))
        created.append(driver)
        return driver

    def fake_collect_page_rows(driver, word):
        return [(f"https://audio/{word}.mp3", f"https://audio/{word}.mp3|{word}|sentence|0|1|0|2")]

    monkeypatch.setattr(scraping, "create_driver", fake_create_driver)
    monkeypatch.setattr(scraping, "collect_page_rows", fake_collect_page_rows)

    scraping.scrap_all_pages_parallel(tmp_path, ["a", "b", "c", "d"], workers=2)

    scraped = (tmp_path / ScrappedDatasetConstants.TEXT_FILE_NAME).read_text(encoding="utf-8").splitlines()
    assert len(created) == 2
    assert all(driver.quit_called for driver in created)
    assert scraped == [
        "https://audio/a.mp3|a|sentence|0|1|0|2",
        "https://audio/c.mp3|c|sentence|0|1|0|2",
        "https://audio/b.mp3|b|sentence|0|1|0|2",
        "https://audio/d.mp3|d|sentence|0|1|0|2",
    ]


def test_download_multiple_accepts_parallel_workers(tmp_path, monkeypatch):
    from dataset_recreation import download_audios

    calls = []

    def fake_download(url, filename, save_dir):
        calls.append((url, filename))
        path = save_dir / filename
        path.write_bytes(b"mp3")
        return path

    monkeypatch.setattr(download_audios, "download", fake_download)
    df = pd.DataFrame(
        {
            ScrappedDatasetConstants.COLUMN_NAMES[0]: [
                "https://audio/1.mp3",
                "https://audio/2.mp3",
                "https://audio/3.mp3",
            ]
        }
    )

    downloaded = download_audios.download_multiple(df, tmp_path, workers=3)

    assert sorted(path.name for path in downloaded) == ["1.mp3", "2.mp3", "3.mp3"]
    assert sorted(name for _, name in calls) == ["1.mp3", "2.mp3", "3.mp3"]


def test_tunisian_dataset_generation_accepts_parallel_workers(tmp_path, monkeypatch):
    from dataset_recreation import generate_tunisian_dataset as generation

    mp3_dir = tmp_path / "mp3"
    mp3_dir.mkdir()
    for name in ("1.mp3", "2.mp3", "3.mp3"):
        (mp3_dir / name).write_bytes(b"mp3")

    monkeypatch.setattr(generation, "_mediainfo", lambda path: {"sample_rate": "44100"})
    monkeypatch.setattr(
        generation,
        "convert_mp3_to_wav",
        lambda audio_name, mp3_audio_path, start_time, save_dir: (save_dir / audio_name.replace(".mp3", ".wav"), 1.0),
    )

    df = pd.DataFrame(
        {
            MetaDataConstants.AUDIO_PATH_COLUMN_NAME: [
                "https://audio/1.mp3",
                "https://audio/2.mp3",
                "https://audio/3.mp3",
            ],
            ScrappedDatasetConstants.TERM_START_TIME: [0.0, 0.0, 0.0],
            MetaDataConstants.TERM_COLUMN_NAME: ["a", "b", "c"],
            MetaDataConstants.SENTENCE_COLUMN_NAME: ["sentence a", "sentence b", "sentence c"],
        }
    )

    generation.tunisian_dataset_generation(mp3_dir, df, tmp_path / "processed", workers=3)

    output = pd.read_csv(tmp_path / "processed" / "complete_text_dataset.tsv", sep="\t")
    assert output["id"].tolist() == [1, 2, 3]
    assert output["duration"].tolist() == [1.0, 1.0, 1.0]


def test_recreate_from_scrape_exposes_worker_arguments():
    from scripts.recreate_legacy_pipeline import recreate_from_scrape

    signature = inspect.signature(recreate_from_scrape)

    assert "workers" in signature.parameters
    assert "scrape_workers" in signature.parameters
    assert "download_workers" in signature.parameters
    assert "process_workers" in signature.parameters
