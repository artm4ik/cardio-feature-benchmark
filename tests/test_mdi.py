import pytest

from types import SimpleNamespace

from cardio_benchmark.methods.mdi import build_mdi_table_from_training_result

from cardio_benchmark.methods.mdi import build_mdi_table


def test_mdi_groups_transformed_features():
    table = build_mdi_table(
        importances=[0.6, 0.1, 0.3],
        transformed_to_original=["age", "cp", "cp"],
        original_features=["age", "cp"],
    )

    age = table[table["feature"] == "age"].iloc[0]
    cp = table[table["feature"] == "cp"].iloc[0]

    assert age["importance"] == 0.6
    assert cp["importance"] == 0.4
    assert age["rank"] == 1
    assert cp["rank"] == 2
    assert list(table.columns) == [
        "method",
        "feature",
        "importance",
        "rank",
    ]
def test_mdi_uses_average_rank_for_ties():
    table = build_mdi_table(
        importances=[0.5, 0.25, 0.25],
        transformed_to_original=["age", "cp", "thal"],
        original_features=["age", "cp", "thal"],
    )

    ranks = table.set_index("feature")["rank"]

    assert ranks["age"] == 1
    assert ranks["cp"] == 2.5
    assert ranks["thal"] == 2.5


def test_mdi_raises_error_on_length_mismatch():
    with pytest.raises(ValueError):
        build_mdi_table(
            importances=[0.6, 0.4],
            transformed_to_original=["age"],
            original_features=["age"],
        )

def test_mdi_raises_error_on_negative_importance():
    with pytest.raises(ValueError):
        build_mdi_table(
            importances=[0.6, -0.1],
            transformed_to_original=["age", "cp"],
            original_features=["age", "cp"],
        )
def test_mdi_rejects_missing_original_feature():
    with pytest.raises(ValueError):
        build_mdi_table(
            importances=[0.6, 0.4],
            transformed_to_original=["age", "cp"],
            original_features=["age", "cp", "thal"],
        )

def test_mdi_uses_fitted_random_forest_from_training_result():
    forest = SimpleNamespace(
        feature_importances_=[0.6, 0.1, 0.3]
    )

    training_result = SimpleNamespace(
        pipeline=SimpleNamespace(
            named_steps={"rf": forest}
        ),
        transformed_to_original=["age", "cp", "cp"],
        original_features=["age", "cp"],
    )

    table = build_mdi_table_from_training_result(training_result)

    values = table.set_index("feature")["importance"]

    assert values["age"] == 0.6
    assert values["cp"] == 0.4
    assert set(table["method"]) == {"mdi"}
