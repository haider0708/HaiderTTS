from pathlib import Path

from scripts.espnet_smoke_train import create_char_token_list, create_key_file
from scripts.espnet_infer import build_espnet_infer_command
from scripts.espnet_smoke_train import build_espnet_train_command


def test_build_espnet_train_command_targets_tiny_gpu_recipe():
    command = build_espnet_train_command(
        espnet_root=Path("/opt/espnet"),
        data_dir=Path("/workspace/espnet_work/data"),
        exp_dir=Path("/workspace/exp/espnet_smoke_tacotron2"),
        config=Path("/workspace/conf/smoke_tacotron2.yaml"),
        token_list=Path("/workspace/exp/espnet_smoke_tacotron2/tokens.txt"),
        train_shape_file=Path("/workspace/exp/espnet_smoke_tacotron2/train_keys.txt"),
        valid_shape_file=Path("/workspace/exp/espnet_smoke_tacotron2/valid_keys.txt"),
        max_iters=2,
        ngpu=1,
    )

    joined = " ".join(command)
    assert "-m espnet2.bin.tts_train" in joined
    assert "--ngpu 1" in joined
    assert "--config /workspace/conf/smoke_tacotron2.yaml" in joined
    assert "--token_list /workspace/exp/espnet_smoke_tacotron2/tokens.txt" in joined
    assert "--output_dir /workspace/exp/espnet_smoke_tacotron2" in joined
    assert "--normalize None" in joined
    assert "--resume false" in joined
    assert "--batch_type unsorted" in joined
    assert "--batch_size 1" in joined
    assert "--train_shape_file /workspace/exp/espnet_smoke_tacotron2/train_keys.txt" in joined


def test_build_espnet_infer_command_uses_checkpoint_and_output_dir():
    command = build_espnet_infer_command(
        espnet_root=Path("/opt/espnet"),
        checkpoint=Path("/workspace/exp/espnet_smoke_tacotron2/valid.loss.ave.pth"),
        output_dir=Path("/workspace/outputs/espnet_smoke"),
        text=Path("/workspace/espnet_work/data/test/text"),
    )

    joined = " ".join(command)
    assert "-m espnet2.bin.tts_inference" in joined
    assert "--output_dir /workspace/outputs/espnet_smoke" in joined
    assert "--model_file /workspace/exp/espnet_smoke_tacotron2/valid.loss.ave.pth" in joined


def test_create_char_token_list_keeps_utf8_arabic_and_space_token(tmp_path):
    train = tmp_path / "data" / "train"
    train.mkdir(parents=True)
    (train / "text").write_text("utt1 سلام تونس\n", encoding="utf-8")

    token_list = create_char_token_list(tmp_path / "data", tmp_path / "tokens.txt")

    tokens = token_list.read_text(encoding="utf-8").splitlines()
    assert tokens[:2] == ["<blank>", "<unk>"]
    assert "<space>" in tokens
    assert "س" in tokens


def test_create_key_file_uses_utterance_ids(tmp_path):
    text = tmp_path / "text"
    text.write_text("utt1 hello\nutt2 world\n", encoding="utf-8")

    key_file = create_key_file(text, tmp_path / "keys.txt")

    assert key_file.read_text(encoding="utf-8") == "utt1\nutt2\n"
