from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_benchmark.model import train_random_forest

DEFAULT_NUMERIC_FEATURES = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "ca",
]
DEFAULT_CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "thal",
]


def _resolve_feature_lists() -> tuple[list[str], list[str]]:
    try:
        from cardio_benchmark.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

        return list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)
    except ImportError:
        return list(DEFAULT_NUMERIC_FEATURES), list(DEFAULT_CATEGORICAL_FEATURES)


def _make_cardio_sample(n_rows: int = 40) -> tuple[pd.DataFrame, pd.Series]:
    num_cols, cat_cols = _resolve_feature_lists()
    all_cols = [*num_cols, *cat_cols]
    rows: list[dict[str, float | int]] = []

    for i in range(n_rows):
        values: dict[str, float | int] = {
            "age": np.nan if i % 9 == 0 else 40.0 + (i % 25),
            "trestbps": 115.0 + (i % 8) * 5.0,
            "chol": 180.0 + (i % 10) * 12.0,
            "thalach": 130.0 + (i % 7) * 6.0,
            "oldpeak": round((i % 5) * 0.6, 1),
            "ca": np.nan if i % 11 == 0 else float(i % 4),
            "sex": float(i % 2),
            "cp": float((i % 4) + 1),
            "fbs": float((i // 3) % 2),
            "restecg": float(i % 3),
            "exang": float((i + 1) % 2),
            "slope": float((i % 3) + 1),
            "thal": np.nan if i % 13 == 0 else float([3.0, 6.0, 7.0][i % 3]),
        }
        ordered = {col: values[col] for col in all_cols}
        ordered["target"] = i % 2
        rows.append(ordered)

    df = pd.DataFrame(rows)
    return df.drop(columns=["target"]), df["target"]


def test_reproducible_split_and_both_classes_present() -> None:
    num_cols, cat_cols = _resolve_feature_lists()
    x, y = _make_cardio_sample(40)

    res1 = train_random_forest(
        x=x,
        y=y,
        numeric_features=num_cols,
        categorical_features=cat_cols,
        test_size=0.2,
        seed=42,
    )
    res2 = train_random_forest(
        x=x,
        y=y,
        numeric_features=num_cols,
        categorical_features=cat_cols,
        test_size=0.2,
        seed=42,
    )

    assert res1.x_test.index.equals(res2.x_test.index)
    assert res1.y_test.equals(res2.y_test)
    assert set(res1.class_counts_train.keys()) == {0, 1}
    assert set(res1.class_counts_test.keys()) == {0, 1}
    assert pytest.approx(res1.test_size_ratio, abs=0.05) == 0.2
    assert 0.0 <= res1.roc_auc <= 1.0


def test_transformed_to_original_matches_importances_and_unseen_category() -> None:
    num_cols, cat_cols = _resolve_feature_lists()
    x, y = _make_cardio_sample(40)

    res = train_random_forest(
        x=x,
        y=y,
        numeric_features=num_cols,
        categorical_features=cat_cols,
        test_size=0.2,
        seed=42,
    )

    rf = res.pipeline.named_steps["rf"]
    assert len(res.transformed_to_original) == len(rf.feature_importances_)
    assert res.original_features == list(x.columns)
    assert set(res.transformed_to_original).issubset(set(res.original_features))

    unseen_row = res.x_test.iloc[[0]].copy()
    unseen_row["thal"] = 999.0
    probabilities = res.pipeline.predict_proba(unseen_row)
    assert probabilities.shape == (1, 2)
    assert np.isclose(probabilities.sum(), 1.0)


@pytest.mark.skipif(
    not Path("data/processed.cleveland.data").exists(),
    reason="Файл data/processed.cleveland.data не скачан локально",
)
def test_real_cleveland_dataset_pipeline() -> None:
    data_mod = pytest.importorskip("cardio_benchmark.data")
    x, y = data_mod.load_cleveland()

    res = train_random_forest(
        x=x,
        y=y,
        numeric_features=list(data_mod.NUMERIC_FEATURES),
        categorical_features=list(data_mod.CATEGORICAL_FEATURES),
        test_size=0.2,
        seed=42,
    )

    assert len(res.x_test) > 0
    assert len(res.y_test) == len(res.x_test)
    assert res.original_features == list(x.columns)
    assert (
        len(res.transformed_to_original)
        == len(res.pipeline.named_steps["rf"].feature_importances_)
    )
    assert 0.5 <= res.roc_auc <= 1.0