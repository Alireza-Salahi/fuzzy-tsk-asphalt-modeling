from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tsk_asphalt_system import (  # noqa: E402
    BASE_INPUTS,
    BEST_RULES_CONFIG,
    DEFAULT_DATASET_PATH,
    TARGETS,
    TSKModel,
    evaluate_models,
    load_and_preprocess_data,
    predict_single_new_sample,
    train_tsk_systems,
)


def test_default_dataset_exists_and_loads():
    assert DEFAULT_DATASET_PATH.exists(), f"Missing dataset at {DEFAULT_DATASET_PATH}"
    artifacts = load_and_preprocess_data()
    assert artifacts["X_train"].shape[0] > artifacts["X_test"].shape[0]
    assert artifacts["X_train"].shape[1] == 10
    assert len(artifacts["selected_features"]) == 10
    assert not np.isnan(artifacts["X_train"]).any()
    assert not np.isnan(artifacts["X_test"]).any()


def test_best_config_training_and_evaluation():
    artifacts = load_and_preprocess_data(DEFAULT_DATASET_PATH, test_size=0.2, random_state=42)
    models = train_tsk_systems(
        X_train=artifacts["X_train"],
        y_train_df=artifacts["y_train_df"],
        n_rules=BEST_RULES_CONFIG,
        ridge_alpha=1e-3,
        fuzziness=2.0,
        random_state=42,
    )
    assert set(models.keys()) == set(TARGETS)
    for target, expected_rules in BEST_RULES_CONFIG.items():
        assert isinstance(models[target], TSKModel)
        assert models[target].n_rules == expected_rules

    results = evaluate_models(
        models=models,
        X_train=artifacts["X_train"],
        X_test=artifacts["X_test"],
        y_train_df=artifacts["y_train_df"],
        y_test_df=artifacts["y_test_df"],
    )
    assert list(results["Output"]) == [
        "Flow",
        "Adjusted Stability",
        "ITSM-20°C",
        "ITSM-30°C",
    ]
    assert (results["RMSE_Train"] > 0).all()
    assert (results["RMSE_Test"] > 0).all()


def test_single_row_prediction_dict_and_list(capsys):
    artifacts = load_and_preprocess_data(DEFAULT_DATASET_PATH, test_size=0.2, random_state=42)
    models = train_tsk_systems(
        X_train=artifacts["X_train"],
        y_train_df=artifacts["y_train_df"],
        n_rules=BEST_RULES_CONFIG,
        random_state=42,
    )

    sample_dict = artifacts["X_base_train_df"].iloc[0].to_dict()
    sample_list = [sample_dict[col] for col in BASE_INPUTS]

    pred_from_dict = predict_single_new_sample(models, artifacts, sample_dict)
    pred_from_list = predict_single_new_sample(models, artifacts, sample_list)
    capsys.readouterr()

    assert set(pred_from_dict.keys()) == {
        "Adjusted Stability",
        "Flow",
        "ITSM-20°C",
        "ITSM-30°C",
    }
    for key in pred_from_dict:
        assert np.isfinite(pred_from_dict[key])
        assert pred_from_dict[key] == pytest.approx(pred_from_list[key], rel=1e-9)
