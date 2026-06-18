import json

import pandas as pd

from dataset_recreation import arabic_to_phonemes as phoneme_module
from dataset_recreation.arabic_to_buckwalter import arabicToBuckwalter
from dataset_recreation.generate_tunisian_dataset import clean_text
from dataset_recreation.scraping import extract_time_from_js_script
from dataset_recreation.split_dataset import split


def test_clean_text_removes_diacritics_and_punctuation():
    assert clean_text("\u0633\u064e\u0644\u064e\u0627\u0645\u060c \u062a\u0648\u0646\u0633!") == (
        "\u0633\u0644\u0627\u0645 \u062a\u0648\u0646\u0633"
    )


def test_arabic_to_buckwalter_keeps_unknown_characters():
    assert arabicToBuckwalter("\u0633\u0644\u0627\u0645 123") == "slAm 123"


def test_arabic_to_phonemes_wraps_text_with_sil(monkeypatch):
    def fake_phonetise(word):
        return [f"phn_{word}"]

    monkeypatch.setattr(phoneme_module, "phonetise", fake_phonetise)

    assert phoneme_module.arabic_to_phonemes("a b") == "sil phn_a sil phn_b sil"


def test_extract_time_from_js_script_returns_term_and_sentence_bounds():
    payload = json.dumps(
        {
            "term": {"start": 0.25, "end": 0.75},
            "sentence": {"start": 1.5, "end": 2.5},
        }
    )

    assert extract_time_from_js_script([payload]) == ([0.25], [0.75], [1.5], [2.5])


def test_split_uses_existing_duration_column_without_audio_dependencies(tmp_path):
    dataset_dir = tmp_path / "dataset"
    manifest_dir = tmp_path / "manifest"
    dataset_dir.mkdir()

    df = pd.DataFrame(
        [
            {
                "id": "utt1",
                "audio": "/wav/utt1.wav",
                "sample_rate": 44100,
                "speaker": "SP1",
                "duration": 421.0,
                "tgt_text": "text one",
            },
            {
                "id": "utt2",
                "audio": "/wav/utt2.wav",
                "sample_rate": 44100,
                "speaker": "SP1",
                "duration": 601.0,
                "tgt_text": "text two",
            },
            {
                "id": "utt3",
                "audio": "/wav/utt3.wav",
                "sample_rate": 44100,
                "speaker": "SP1",
                "duration": 10.0,
                "tgt_text": "text three",
            },
        ]
    )
    df.to_csv(dataset_dir / "complete_text_dataset.tsv", sep="\t")

    split(dataset_dir, manifest_dir, "ar")

    assert (manifest_dir / "test.tsv").exists()
    assert (manifest_dir / "dev.tsv").exists()
    assert (manifest_dir / "train.tsv").exists()
    assert pd.read_csv(manifest_dir / "test.tsv", sep="\t")["id"].tolist() == ["utt1"]
    assert pd.read_csv(manifest_dir / "dev.tsv", sep="\t")["id"].tolist() == ["utt2"]
    assert pd.read_csv(manifest_dir / "train.tsv", sep="\t")["id"].tolist() == ["utt3"]


def test_split_tiny_fixture_still_creates_all_splits(tmp_path):
    dataset_dir = tmp_path / "dataset"
    manifest_dir = tmp_path / "manifest"
    dataset_dir.mkdir()

    pd.DataFrame(
        [
            {
                "id": f"utt{index}",
                "audio": f"/wav/utt{index}.wav",
                "sample_rate": 44100,
                "speaker": "SP1",
                "duration": 1.0,
                "tgt_text": f"text {index}",
            }
            for index in range(1, 4)
        ]
    ).to_csv(dataset_dir / "complete_text_dataset.tsv", sep="\t")

    split(dataset_dir, manifest_dir, "ar")

    assert pd.read_csv(manifest_dir / "test.tsv", sep="\t")["id"].tolist() == ["utt1"]
    assert pd.read_csv(manifest_dir / "dev.tsv", sep="\t")["id"].tolist() == ["utt2"]
    assert pd.read_csv(manifest_dir / "train.tsv", sep="\t")["id"].tolist() == ["utt3"]
