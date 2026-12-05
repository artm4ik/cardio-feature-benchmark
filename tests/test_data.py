import pandas as pd
import pytest

from cardio_benchmark.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_cleveland


@pytest.fixture
def cleveland_file(tmp_path):
    path = tmp_path / "processed.cleveland.data"
    rows = [f"63,1,1,145,233,1,2,150,0,2.3,3,?,6,{label}" for label in range(5)]
    path.write_text("\n".join((rows * 61)[:303]), encoding="utf-8")
    return path


def test_load_cleveland_preserves_source_schema_and_maps_the_target(cleveland_file):
    features, target = load_cleveland(cleveland_file)

    assert features.shape == (303, 13)
    assert features.columns.tolist() == [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal",
    ]
    assert set(NUMERIC_FEATURES).isdisjoint(CATEGORICAL_FEATURES)
    assert set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) == set(features.columns)
    assert features.at[0, "oldpeak"] == 2.3
    assert pd.isna(features.at[0, "ca"])
    assert target.index.equals(features.index)
    assert target.iloc[:5].tolist() == [0, 1, 1, 1, 1]


def test_load_cleveland_tells_the_user_where_to_get_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="archive.ics.uci.edu"):
        load_cleveland(tmp_path / "missing.data")


def test_load_cleveland_rejects_an_incomplete_file(cleveland_file):
    first_row = cleveland_file.read_text(encoding="utf-8").splitlines()[0]
    cleveland_file.write_text(first_row, encoding="utf-8")

    with pytest.raises(ValueError, match=r"\(303, 14\)"):
        load_cleveland(cleveland_file)


@pytest.mark.parametrize("invalid_target", ["?", "5", "1.5"])
def test_load_cleveland_rejects_invalid_target(cleveland_file, invalid_target):
    rows = cleveland_file.read_text(encoding="utf-8").splitlines()
    rows[0] = f"{rows[0].rsplit(',', 1)[0]},{invalid_target}"
    cleveland_file.write_text("\n".join(rows), encoding="utf-8")

    with pytest.raises(ValueError, match="num"):
        load_cleveland(cleveland_file)
