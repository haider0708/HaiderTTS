from scripts.download_zenodo_checkpoint import DEFAULT_PRETRAINED_MODEL, PRETRAINED_MODELS


def test_default_pretrained_model_is_tacotron2_ljspeech():
    model = PRETRAINED_MODELS[DEFAULT_PRETRAINED_MODEL]

    assert DEFAULT_PRETRAINED_MODEL == "tacotron2_ljspeech"
    assert model["expected_tts"] == "tacotron2"
    assert "3989498" in model["url"]
    assert "tacotron2" in model["url"]
    assert "transformer" not in model["url"]
