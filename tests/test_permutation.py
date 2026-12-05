from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from cardio_benchmark.methods import permutation


def test_reproducible_on_unmodified_holdout():
    x = pd.DataFrame({"constant": 1, "category": ["A", "B"] * 60})
    y = pd.Series([0, 1] * 60, index=x.index)
    pipeline = make_pipeline(
        ColumnTransformer(
            [("encode", OneHotEncoder(handle_unknown="ignore"), ["category"])],
            remainder="passthrough",
        ),
        RandomForestClassifier(n_estimators=20, random_state=42),
    )
    pipeline.fit(x.iloc[:80], y.iloc[:80])
    x_test, y_test = x.iloc[80:].copy(), y.iloc[80:]
    original = x_test.copy(deep=True)

    result = permutation.compute_permutation_importance(pipeline, x_test, y_test)
    repeated = permutation.compute_permutation_importance(pipeline, x_test, y_test)

    pd.testing.assert_frame_equal(result, repeated)
    pd.testing.assert_frame_equal(x_test, original)
    assert result["feature"].tolist() == ["constant", "category"]
    assert result["rank"].tolist() == [2.0, 1.0]
    assert result["importance"].iloc[0] == 0
    assert result["importance"].iloc[1] > 0


def test_preserves_signed_scores_and_uses_average_ranks(monkeypatch):
    x_test = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
    y_test = pd.Series([0, 1], index=x_test.index)
    pipeline = Mock()
    evaluate = Mock(return_value=SimpleNamespace(importances_mean=[-0.1, 0.3, -0.1]))
    monkeypatch.setattr(permutation, "permutation_importance", evaluate)

    result = permutation.compute_permutation_importance(pipeline, x_test, y_test)

    evaluate.assert_called_once_with(
        pipeline, x_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42
    )
    pipeline.fit.assert_not_called()
    assert result.columns.tolist() == ["method", "feature", "importance", "rank"]
    assert result["method"].tolist() == ["permutation"] * 3
    assert result["feature"].tolist() == ["a", "b", "c"]
    assert result["importance"].tolist() == [-0.1, 0.3, -0.1]
    assert result["rank"].tolist() == [2.5, 1.0, 2.5]


@pytest.mark.parametrize(
    ("y_test", "message"),
    [
        (pd.Series([0, 1], index=[11, 10]), "Индексы"),
        (pd.Series([1, 1], index=[10, 11]), "ровно два класса"),
    ],
)
def test_rejects_invalid_targets(y_test, message):
    x_test = pd.DataFrame({"a": [1, 2]}, index=[10, 11])
    with pytest.raises(ValueError, match=message):
        permutation.compute_permutation_importance(Mock(), x_test, y_test)
