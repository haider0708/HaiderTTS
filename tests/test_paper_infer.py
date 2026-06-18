from pathlib import Path

from scripts.paper_infer import build_paper_infer_command


def test_build_paper_infer_command_includes_vocoder_when_provided(tmp_path):
    command = build_paper_infer_command(
        checkpoint=tmp_path / "exp" / "transfer" / "checkpoint.pth",
        train_config=tmp_path / "exp" / "transfer" / "config.yaml",
        text=tmp_path / "data" / "test" / "text",
        output_dir=tmp_path / "outputs" / "paper" / "inference",
        vocoder_checkpoint=tmp_path / "exp" / "vocoder" / "checkpoint.pkl",
        vocoder_config=Path("conf/paper_parallel_wavegan_6gb.yaml"),
        ngpu=1,
    )

    assert "--vocoder_file" in command
    assert command[command.index("--vocoder_config") + 1] == "conf/paper_parallel_wavegan_6gb.yaml"
    assert command[command.index("--model_file") + 1].endswith("checkpoint.pth")
