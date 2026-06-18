import pandas as pd

from scripts.fetch_seed_source import fetch_seed_source


def test_fetch_seed_source_downloads_and_normalizes_hf_file(tmp_path):
    downloaded = tmp_path / "downloaded.csv"
    pd.DataFrame({"tn": ["سلام", "لاباس"]}).to_csv(downloaded, index=False)

    def fake_download(repo_id, filename, repo_type):
        assert repo_id == "achermiti/derja"
        assert filename == "tunsi_english_data.csv"
        assert repo_type == "dataset"
        return str(downloaded)

    output = fetch_seed_source(tmp_path / "seed", download_fn=fake_download)

    assert output.name == "tunsi_english_data.csv"
    assert pd.read_csv(output)["tn"].tolist() == ["سلام", "لاباس"]
