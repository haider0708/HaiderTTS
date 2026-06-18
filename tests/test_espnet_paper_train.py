import sys
from pathlib import Path

from scripts.espnet_paper_train import (
    PAPER_TRAINING_PROFILES,
    build_paper_train_command,
    create_key_file,
    create_token_list,
    find_pretrained_checkpoint,
    run_paper_training,
)


def _write_text(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_create_phoneme_token_list_uses_space_delimited_units(tmp_path):
    _write_text(tmp_path / "data" / "train" / "text", ["utt1 sil a b sil", "utt2 sil b c sil"])
    _write_text(tmp_path / "data" / "dev" / "text", ["utt3 sil d sil"])

    output = create_token_list(tmp_path / "data", tmp_path / "tokens.txt", token_type="phn")

    assert output.read_text(encoding="utf-8").splitlines() == [
        "<blank>",
        "<unk>",
        "a",
        "b",
        "c",
        "d",
        "sil",
    ]


def test_create_key_file_writes_numeric_shape_lengths(tmp_path):
    _write_text(tmp_path / "data" / "train" / "text", ["utt1 sil a b sil", "utt2 sil c sil"])

    output = create_key_file(tmp_path / "data" / "train" / "text", tmp_path / "train_shape.txt")

    assert output.read_text(encoding="utf-8").splitlines() == ["utt1 4", "utt2 3"]


def test_build_from_scratch_command_uses_paper_hyperparameter_overrides(tmp_path):
    profile = PAPER_TRAINING_PROFILES["from_scratch"]

    command = build_paper_train_command(
        data_dir=tmp_path / "data_phn",
        exp_dir=tmp_path / "exp" / "paper_from_scratch",
        config=Path("conf/paper_tacotron2_from_scratch_6gb.yaml"),
        token_list=tmp_path / "tokens.txt",
        train_shape_file=tmp_path / "train_keys.txt",
        valid_shape_file=tmp_path / "valid_keys.txt",
        profile=profile,
        ngpu=1,
        resume=True,
    )

    assert command[:3] == [sys.executable, "-m", "espnet2.bin.tts_train"]
    assert command[command.index("--token_type") + 1] == "phn"
    assert command[command.index("--max_epoch") + 1] == "250"
    assert command[command.index("--resume") + 1] == "true"
    assert command[command.index("--batch_bins") + 1] == str(profile.batch_bins_6gb)


def test_build_transfer_command_includes_init_param(tmp_path):
    profile = PAPER_TRAINING_PROFILES["transfer_english"]
    checkpoint = tmp_path / "downloads" / "pretrained" / "model" / "checkpoint.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("checkpoint", encoding="utf-8")

    command = build_paper_train_command(
        data_dir=tmp_path / "data_phn_22050",
        exp_dir=tmp_path / "exp" / "paper_transfer_english",
        config=Path("conf/paper_tacotron2_transfer_english_6gb.yaml"),
        token_list=tmp_path / "tokens.txt",
        train_shape_file=tmp_path / "train_keys.txt",
        valid_shape_file=tmp_path / "valid_keys.txt",
        profile=profile,
        pretrained_checkpoint=checkpoint,
        ngpu=1,
        resume=False,
    )

    assert command[command.index("--max_epoch") + 1] == "120"
    assert "--init_param" in command
    assert command[command.index("--init_param") + 1].endswith("checkpoint.pth:::tts.enc.embed")
    assert command[command.index("--ignore_init_mismatch") + 1] == "true"


def test_find_pretrained_checkpoint_prefers_checkpoint_named_file(tmp_path):
    extracted = tmp_path / "downloads" / "pretrained" / "extracted"
    (extracted / "a").mkdir(parents=True)
    (extracted / "b").mkdir()
    (extracted / "a" / "valid.loss.ave.pth").write_text("valid", encoding="utf-8")
    (extracted / "b" / "checkpoint.pth").write_text("checkpoint", encoding="utf-8")

    assert find_pretrained_checkpoint(extracted).name == "checkpoint.pth"


def test_print_command_does_not_require_prepared_data(tmp_path, capsys):
    exit_code = run_paper_training(
        profile_name="from_scratch",
        data_dir=tmp_path / "missing_data",
        exp_dir=tmp_path / "exp" / "from_scratch",
        max_epoch=1,
        num_iters_per_epoch=2,
        print_command=True,
    )

    assert exit_code == 0
    assert "espnet2.bin.tts_train" in capsys.readouterr().out


def test_print_transfer_command_resolves_nested_pretrained_checkpoint(tmp_path, capsys):
    checkpoint = tmp_path / "downloads" / "pretrained" / "extracted" / "exp" / "tts" / "train.loss.ave_5best.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("checkpoint", encoding="utf-8")

    exit_code = run_paper_training(
        profile_name="transfer_english",
        data_dir=tmp_path / "missing_data",
        exp_dir=tmp_path / "exp" / "transfer",
        pretrained_dir=tmp_path / "downloads" / "pretrained" / "extracted",
        print_command=True,
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "train.loss.ave_5best.pth:::tts.enc.embed" in output
    assert "extracted/checkpoint.pth" not in output
