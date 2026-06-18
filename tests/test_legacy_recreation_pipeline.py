from scripts.recreate_legacy_pipeline import LegacyRecreationPaths, reset_generated_outputs


def test_legacy_recreation_paths_keep_expected_layout(tmp_path):
    paths = LegacyRecreationPaths.from_root(tmp_path / "data", tmp_path / "espnet_work")

    assert paths.seed_dir == tmp_path / "data" / "raw" / "seed"
    assert paths.scraped_dir == tmp_path / "data" / "raw" / "scraped"
    assert paths.mp3_dir == tmp_path / "data" / "raw" / "mp3"
    assert paths.processed_dir == tmp_path / "data" / "processed"
    assert paths.manifest_dir == tmp_path / "data" / "manifests"
    assert paths.espnet_data_dir == tmp_path / "espnet_work" / "data"


def test_reset_generated_outputs_removes_stale_metadata_without_touching_audio(tmp_path):
    paths = LegacyRecreationPaths.from_root(tmp_path / "data", tmp_path / "espnet_work")
    stale_scrape = paths.scraped_dir / "scrapped_tunisian_dataset.txt"
    stale_text = paths.espnet_data_dir / "train" / "text"
    audio = paths.mp3_dir / "0001.mp3"
    for path in (stale_scrape, stale_text, audio):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stale", encoding="utf-8")

    reset_generated_outputs(paths)

    assert not stale_scrape.exists()
    assert not stale_text.exists()
    assert audio.exists()
