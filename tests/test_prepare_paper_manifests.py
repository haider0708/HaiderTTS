import pandas as pd

from dataset_recreation import arabic_to_phonemes as phoneme_module
from scripts.prepare_paper_manifests import prepare_paper_manifests


def test_prepare_paper_manifests_writes_isolated_alphabet_dirs(tmp_path, monkeypatch):
    def fake_phonetise(word):
        return [f"phn_{word}"]

    monkeypatch.setattr(phoneme_module, "phonetise", fake_phonetise)
    processed_dir = tmp_path / "data_paper" / "processed"
    processed_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"id": "utt1", "audio": "/wav/utt1.wav", "sample_rate": 44100, "speaker": "SP1", "duration": 1.0, "tgt_text": "a"},
            {"id": "utt2", "audio": "/wav/utt2.wav", "sample_rate": 44100, "speaker": "SP1", "duration": 1.0, "tgt_text": "b"},
            {"id": "utt3", "audio": "/wav/utt3.wav", "sample_rate": 44100, "speaker": "SP1", "duration": 1.0, "tgt_text": "c"},
        ]
    ).to_csv(processed_dir / "complete_text_dataset.tsv", sep="\t")

    outputs = prepare_paper_manifests(
        processed_dir=processed_dir,
        manifest_root=tmp_path / "data_paper" / "manifests",
        espnet_work_dir=tmp_path / "espnet_work_paper",
        alphabets=("ar", "bw", "phn"),
    )

    assert (processed_dir / "train.tsv").exists()
    assert (processed_dir / "dev.tsv").exists()
    assert (processed_dir / "test.tsv").exists()
    assert (outputs["phn_manifest_dir"] / "train.tsv").exists()
    assert (outputs["phn_espnet_data_dir"] / "train" / "text").exists()
    assert "sil phn_c sil" in (outputs["phn_espnet_data_dir"] / "train" / "text").read_text(encoding="utf-8")
    assert (outputs["ar_manifest_dir"] / "test.tsv").exists()
    assert (outputs["bw_manifest_dir"] / "dev.tsv").exists()
