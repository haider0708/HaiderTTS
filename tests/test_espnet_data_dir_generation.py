import pandas as pd

from espnet_experiments.tools.data_dir_generation import generate_data_dirs


def test_generate_data_dirs_creates_kaldi_style_files(tmp_path):
    manifests = tmp_path / "manifests"
    output = tmp_path / "data"
    manifests.mkdir()
    pd.DataFrame(
        [
            {
                "id": "utt1",
                "audio": "/wav/utt1.wav",
                "speaker": "speaker one",
                "tgt_text": "hello world",
                "duration": 1.0,
            },
            {
                "id": "utt2",
                "audio": "/wav/utt2.wav",
                "speaker": "speaker one",
                "tgt_text": "second line",
                "duration": 1.2,
            },
        ]
    ).to_csv(manifests / "train.tsv", sep="\t", index=False)

    generate_data_dirs(manifests, output)

    train_dir = output / "train"
    assert (train_dir / "text").read_text(encoding="utf-8") == (
        "utt1 hello world\nutt2 second line\n"
    )
    assert (train_dir / "wav.scp").read_text(encoding="utf-8") == (
        "utt1 /wav/utt1.wav\nutt2 /wav/utt2.wav\n"
    )
    assert (train_dir / "utt2spk").read_text(encoding="utf-8") == (
        "utt1 speaker_one\nutt2 speaker_one\n"
    )
    assert (train_dir / "spk2utt").read_text(encoding="utf-8") == (
        "speaker_one utt1 utt2\n"
    )
