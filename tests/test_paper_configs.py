from pathlib import Path

import yaml


def test_paper_from_scratch_config_matches_lrec_hyperparameters():
    config = yaml.safe_load(Path("conf/paper_tacotron2_from_scratch_6gb.yaml").read_text(encoding="utf-8"))

    assert config["tts"] == "tacotron2"
    assert config["tts_conf"]["reduction_factor"] == 5
    assert config["tts_conf"]["bce_pos_weight"] == 20.0
    assert config["optim_conf"]["lr"] == 5.0e-4
    assert config["max_epoch"] == 250
    assert config["batch_bins"] <= 1600000


def test_paper_transfer_config_matches_english_ljspeech_hyperparameters():
    config = yaml.safe_load(Path("conf/paper_tacotron2_transfer_english_6gb.yaml").read_text(encoding="utf-8"))

    assert config["tts"] == "tacotron2"
    assert config["tts_conf"]["reduction_factor"] == 3
    assert config["tts_conf"]["bce_pos_weight"] == 20.0
    assert config["optim_conf"]["lr"] == 1.0e-3
    assert config["max_epoch"] == 120
    assert config["batch_bins"] <= 1200000


def test_parallel_wavegan_config_is_present_for_paper_vocoder():
    config = yaml.safe_load(Path("conf/paper_parallel_wavegan_6gb.yaml").read_text(encoding="utf-8"))

    assert config["generator_type"] == "ParallelWaveGANGenerator"
    assert config["sampling_rate"] == 44100
    assert config["batch_size"] <= 4
