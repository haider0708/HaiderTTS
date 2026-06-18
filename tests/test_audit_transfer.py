import zipfile

from scripts.audit_transfer import audit_transfer_checkpoint


def test_audit_transfer_checkpoint_finds_archive_config_and_checkpoint(tmp_path):
    pretrained = tmp_path / "pretrained"
    pretrained.mkdir()
    archive = pretrained / "model.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("exp/model/config.yaml", "tts: transformer\n")
        zf.writestr("exp/model/checkpoint.pth", "checkpoint")

    report = audit_transfer_checkpoint(pretrained)

    assert report["valid_archives"] == [str(archive)]
    assert report["config_candidates"] == ["exp/model/config.yaml"]
    assert report["checkpoint_candidates"] == ["exp/model/checkpoint.pth"]
    assert report["espnet_load"] is None


def test_audit_transfer_checkpoint_selects_expected_tts_archive(tmp_path):
    pretrained = tmp_path / "pretrained"
    pretrained.mkdir()
    transformer_archive = pretrained / "aaa_transformer.zip"
    tacotron_archive = pretrained / "zzz_tacotron2.zip"
    with zipfile.ZipFile(transformer_archive, "w") as zf:
        zf.writestr("exp/transformer/config.yaml", "tts: transformer\n")
        zf.writestr("exp/transformer/checkpoint.pth", "checkpoint")
    with zipfile.ZipFile(tacotron_archive, "w") as zf:
        zf.writestr("exp/tacotron/config.yaml", "tts: tacotron2\n")
        zf.writestr("exp/tacotron/checkpoint.pth", "checkpoint")

    report = audit_transfer_checkpoint(pretrained, expected_tts="tacotron2")

    assert report["selected_archive"] == str(tacotron_archive)
    assert report["expected_tts"] == "tacotron2"
    assert report["config_candidates"] == ["exp/tacotron/config.yaml"]
