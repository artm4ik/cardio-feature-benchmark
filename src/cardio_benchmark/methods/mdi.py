
import numpy as np
import pandas as pd


def aggregate_mdi(importances, transformed_to_original):
    """
    Объединяет важности преобразованных признаков
    по исходным признакам.
    """
    importances = np.asarray(importances, dtype=float)
    transformed_to_original = list(transformed_to_original)

    if importances.ndim != 1:
        raise ValueError("Importances must be a one-dimensional array")

    if len(importances) != len(transformed_to_original):
        raise ValueError(
            "Number of importances must match number of transformed features"
        )

    if not np.all(np.isfinite(importances)):
        raise ValueError("Importances must contain only finite values")

    if np.any(importances < 0):
        raise ValueError("Importances cannot be negative")

    result = {}

    for feature, importance in zip(transformed_to_original, importances):
        result[feature] = result.get(feature, 0.0) + importance

    return result


def build_mdi_table(
    importances,
    transformed_to_original,
    original_features,
):
    original_features = list(original_features)

    if len(original_features) != len(set(original_features)):
        raise ValueError("Original features must not contain duplicates")

    if not original_features:
        raise ValueError("Original features cannot be empty")

    importances = np.asarray(importances, dtype=float)

    aggregated = aggregate_mdi(
        importances,
        transformed_to_original,
    )

    if set(aggregated) != set(original_features):
        raise ValueError(
            "Aggregated features do not match original features"
        )

    if not np.isclose(
        sum(aggregated.values()),
        np.sum(importances),
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError("Total importance changed during aggregation")

    table = pd.DataFrame({
        "method": "mdi",
        "feature": list(aggregated.keys()),
        "importance": list(aggregated.values()),
    })

    table["rank"] = table["importance"].rank(
        method="average",
        ascending=False,
    )

    table = table[["method", "feature", "importance", "rank"]]

    return table.sort_values(
        "rank",
        ascending=True,
    ).reset_index(drop=True)
def build_mdi_table_from_training_result(training_result):
    """
    Строит MDI-таблицу на основе результата обучения Random Forest.
    """
    pipeline = training_result.pipeline

    if "rf" not in pipeline.named_steps:
        raise ValueError(
            "Pipeline must contain a trained Random Forest step named 'rf'"
        )

    forest = pipeline.named_steps["rf"]

    if not hasattr(forest, "feature_importances_"):
        raise ValueError(
            "Random Forest must be fitted and have feature_importances_"
        )

    return build_mdi_table(
        importances=forest.feature_importances_,
        transformed_to_original=training_result.transformed_to_original,
        original_features=training_result.original_features,
    )