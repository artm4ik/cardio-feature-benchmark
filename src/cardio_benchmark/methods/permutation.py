import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline


def compute_permutation_importance(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    seed: int = 42,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Return the mean ROC-AUC drop and rank for each original feature."""
    if not isinstance(x_test, pd.DataFrame) or not isinstance(y_test, pd.Series):
        raise TypeError("Ожидаются pandas.DataFrame для x_test и pandas.Series для y_test.")
    if not x_test.index.equals(y_test.index):
        raise ValueError("Индексы x_test и y_test должны совпадать в том же порядке.")
    if y_test.hasnans or y_test.nunique() != 2:
        raise ValueError("В y_test должны быть ровно два класса и ни одного пропуска.")
    if len(x_test.columns) == 0 or not x_test.columns.is_unique:
        raise ValueError("В x_test нужны исходные признаки с уникальными именами.")

    result = permutation_importance(
        pipeline,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
    )
    rankings = pd.DataFrame(
        {
            "method": "permutation",
            "feature": x_test.columns,
            "importance": result.importances_mean,
        }
    )
    rankings["rank"] = rankings["importance"].rank(method="average", ascending=False)
    return rankings
