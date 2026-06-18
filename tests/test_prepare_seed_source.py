import pandas as pd
import pytest

from scripts.prepare_seed_source import normalize_seed_file


def test_normalize_seed_file_writes_legacy_tunsi_english_shape(tmp_path):
    source = tmp_path / "source.csv"
    output_dir = tmp_path / "normalized"
    pd.DataFrame({"derja": ["سلام", "شنوة أخبارك؟"], "en": ["hi", "how are you?"]}).to_csv(
        source, index=False
    )

    output = normalize_seed_file(source, output_dir, source_column="derja", limit=1)

    assert output == output_dir / "tunsi_english_data.csv"
    assert pd.read_csv(output)["tn"].tolist() == ["سلام"]


def test_normalize_seed_file_requires_tunisian_column(tmp_path):
    source = tmp_path / "source.csv"
    pd.DataFrame({"english": ["hello"]}).to_csv(source, index=False)

    with pytest.raises(ValueError, match="No Tunisian text column"):
        normalize_seed_file(source, tmp_path / "normalized")
