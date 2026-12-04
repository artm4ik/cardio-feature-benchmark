import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from cardio_benchmark.model import train_random_forest


def _make_sample_dataset() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.DataFrame(
        {
            "age": [45.0, 58.0, np.nan, 63.0, 41.0, 52.0, 70.0, 48.0, 60.0, 55.0],
            "cp": ["typical", "asymptomatic", "non_anginal", np.nan, "typical",
                   "asymptomatic", "non_anginal", "typical", "asymptomatic", "non_anginal"],
            "target": [0, 1, 0, 1, 0, 1, 1, 0, 1, 0],
        }
    )
    x = df[["age", "cp"]]
    y = df["target"]
    return x, y


def test_random_forest_pipeline_contract_and_reproducibility() -> None:
    x, y = _make_sample_dataset()

    res_1 = train_random_forest(
        x=x,
        y=y,
        numeric_features=["age"],
        categorical_features=["cp"],
        test_size=0.2,
        seed=42,
        n_estimators=100,
    )
    res_2 = train_random_forest(
        x=x,
        y=y,
        numeric_features=["age"],
        categorical_features=["cp"],
        test_size=0.2,
        seed=42,
        n_estimators=100,
    )

    assert res_1.x_test.index.equals(res_2.x_test.index)
    assert np.array_equal(np.asarray(res_1.y_test), np.asarray(res_2.y_test))

    _, x_test_expected, _, y_test_expected = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )
    assert res_1.x_test.index.equals(x_test_expected.index)
    assert set(res_1.class_counts_train.keys()) == {0, 1}
    assert set(res_1.class_counts_test.keys()) == {0, 1}

    rf_model = res_1.pipeline.named_steps["rf"]
    assert len(res_1.transformed_to_original) == len(rf_model.feature_importances_)
    assert res_1.original_features == ["age", "cp"]
    assert 0.0 <= res_1.roc_auc <= 1.0

    # Проверка передачи исходного X_test напрямую в pipeline
    proba = res_1.pipeline.predict_proba(res_1.x_test)
    assert proba.shape == (len(res_1.x_test), 2)


def test_unseen_category_in_test_does_not_fail() -> None:
    x, y = _make_sample_dataset()
    result = train_random_forest(
        x=x,
        y=y,
        numeric_features=["age"],
        categorical_features=["cp"],
        test_size=0.2,
        seed=42,
        n_estimators=50,
    )

    unseen_df = pd.DataFrame(
        {
            "age": [50.0, 62.0],
            "cp": ["brand_new_unseen_category", "another_unseen_cat"],
        }
    )
    preds = result.pipeline.predict(unseen_df)
    probas = result.pipeline.predict_proba(unseen_df)

    assert len(preds) == 2
    assert probas.shape == (2, 2)