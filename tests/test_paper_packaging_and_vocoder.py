import json
from pathlib import Path

import pytest

from scripts.package_paper_model import package_paper_model
from scripts.paper_vocoder import build_parallel_wavegan_train_command


def test_build_parallel_wavegan_train_command_points_at_config_and_dumpdir(tmp_path):
    command = build_parallel_wavegan_train_command(
        config=Path("conf/paper_parallel_wavegan_6gb.yaml"),
        train_dumpdir=tmp_path / "dump" / "train" / "raw",
        dev_dumpdir=tmp_path / "dump" / "dev" / "raw",
        outdir=tmp_path / "exp" / "parallel_wavegan",
    )

    assert command[:3] == ["python", "-m", "parallel_wavegan.bin.train"]
    assert command[command.index("--config") + 1] == "conf/paper_parallel_wavegan_6gb.yaml"
    assert command[command.index("--train-dumpdir") + 1].endswith("dump/train/raw")
    assert command[command.index("--dev-dumpdir") + 1].endswith("dump/dev/raw")


def test_package_paper_model_collects_acoustic_vocoder_and_metadata(tmp_path):
    from_scratch = tmp_path / "exp" / "from_scratch" / "checkpoint.pth"
    transfer = tmp_path / "exp" / "transfer" / "checkpoint.pth"
    vocoder = tmp_path / "exp" / "vocoder" / "checkpoint.pkl"
    config = tmp_path / "conf" / "config.yaml"
    token_list = tmp_path / "tokens.txt"
    evaluation = tmp_path / "evaluation.json"
    for path, text in (
        (from_scratch, "from"),
        (transfer, "transfer"),
        (vocoder, "vocoder"),
        (config, "config"),
        (token_list, "<blank>\nsil\n"),
        (evaluation, "{}"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    package_dir = package_paper_model(
        output_dir=tmp_path / "package",
        from_scratch_checkpoint=from_scratch,
        transfer_english_checkpoint=transfer,
        vocoder_checkpoint=vocoder,
        config=config,
        token_list=token_list,
        evaluation_report=evaluation,
        metadata={"paper_mode": True},
    )

    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["metadata"]["paper_mode"] is True
    assert (package_dir / "acoustic_from_scratch" / "checkpoint.pth").exists()
    assert (package_dir / "acoustic_transfer_english" / "checkpoint.pth").exists()
    assert (package_dir / "vocoder" / "checkpoint.pkl").exists()
    assert "Paper-Parity" in (package_dir / "README.md").read_text(encoding="utf-8")


def test_package_paper_model_validates_inputs_before_writing(tmp_path):
    existing_output = tmp_path / "package"
    existing_output.mkdir()
    sentinel = existing_output / "keep.txt"
    sentinel.write_text("do not delete on validation failure", encoding="utf-8")
    from_scratch = tmp_path / "checkpoint.pth"
    from_scratch.write_text("checkpoint", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="transfer"):
        package_paper_model(
            output_dir=existing_output,
            from_scratch_checkpoint=from_scratch,
            transfer_english_checkpoint=tmp_path / "missing_transfer.pth",
            vocoder_checkpoint=tmp_path / "missing_vocoder.pkl",
            config=tmp_path / "missing_config.yaml",
            token_list=tmp_path / "missing_tokens.txt",
            evaluation_report=tmp_path / "missing_eval.json",
        )

    assert sentinel.read_text(encoding="utf-8") == "do not delete on validation failure"
