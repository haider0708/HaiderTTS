import json
from pathlib import Path

from scripts.package_model import package_model


def test_package_model_copies_artifacts_and_writes_manifest(tmp_path):
    checkpoint = tmp_path / "exp" / "checkpoint.pth"
    config = tmp_path / "conf" / "train.yaml"
    token_list = tmp_path / "tokens" / "token_list"
    for path, text in (
        (checkpoint, "checkpoint"),
        (config, "config"),
        (token_list, "<blank>\nس\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    package_dir = package_model(
        checkpoint=checkpoint,
        config=config,
        token_list=token_list,
        output_dir=tmp_path / "outputs" / "model_package",
        metadata={"recipe": "espnet_smoke"},
    )

    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["metadata"]["recipe"] == "espnet_smoke"
    assert (package_dir / "checkpoint.pth").exists()
    assert (package_dir / "train.yaml").exists()
    assert (package_dir / "token_list").exists()
    assert "Reload" in (package_dir / "README.md").read_text(encoding="utf-8")
