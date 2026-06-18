import wave

import pandas as pd

from scripts.infer_smoke import run_smoke_inference
from scripts.recreate_dataset import recreate_synthetic_dataset
from scripts.smoke_train import run_smoke_training


def test_recreate_synthetic_dataset_creates_legacy_artifacts(tmp_path):
    seed = tmp_path / "seed.csv"
    pd.DataFrame({"tn": ["سلام", "شنوة أخبارك", "يعطيك الصحة", "نهارك زين"]}).to_csv(
        seed, index=False
    )

    artifacts = recreate_synthetic_dataset(
        seed_source=seed,
        output_root=tmp_path / "data",
        espnet_work_dir=tmp_path / "espnet_work",
        sample_limit=4,
    )

    assert artifacts.processed_tsv.exists()
    assert artifacts.scraped_txt.name == "scrapped_tunisian_dataset.txt"
    assert artifacts.train_text.exists()
    assert pd.read_csv(artifacts.processed_tsv, sep="\t")["speaker"].unique().tolist() == [
        "SP1"
    ]
    assert (tmp_path / "espnet_work" / "data" / "dev" / "text").exists()
    assert (tmp_path / "espnet_work" / "data" / "test" / "text").exists()


def test_smoke_train_and_inference_create_model_and_wav(tmp_path):
    data_dir = tmp_path / "espnet_work" / "data" / "train"
    data_dir.mkdir(parents=True)
    (data_dir / "text").write_text("utt1 سلام\nutt2 تونس\n", encoding="utf-8")

    checkpoint = run_smoke_training(
        espnet_data_dir=tmp_path / "espnet_work" / "data",
        exp_dir=tmp_path / "exp" / "smoke_tacotron2",
        max_iters=2,
    )
    output_wav = run_smoke_inference(
        checkpoint_path=checkpoint,
        text="سلام تونس",
        output_path=tmp_path / "outputs" / "smoke_inference.wav",
    )

    assert checkpoint.name.startswith("checkpoint")
    with wave.open(str(output_wav), "rb") as wav:
        assert wav.getframerate() == 22050
        assert wav.getnframes() > 0
