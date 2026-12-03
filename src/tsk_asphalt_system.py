"""
Takagi-Sugeno-Kang (TSK) Fuzzy System for Asphalt Property Prediction

This script implements a full workflow:
1) Data loading and preprocessing
2) Basic feature engineering + feature selection
3) Design of 4 separate TSK fuzzy models (one per output)
4) Rule consequent tuning using ridge-regularized least squares
5) RMSE evaluation on train/test + end-user single-row inference
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd


# -----------------------------
# Paths & Configuration
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "datasets" / "asphalt-dataset.csv"

BEST_RULES_CONFIG: Dict[str, int] = {
    "flow": 6,
    "stability": 4,
    "itsm20": 4,
    "itsm30": 10,
}

BASE_INPUTS = [
    "viscosity",
    "pb",
    "pbe",
    "gmm",
    "unit_weight",
    "va",
    "p200",
    "p4",
    "p38",
    "p34",
]

TARGETS = ["stability", "flow", "itsm20", "itsm30"]

INPUT_ALIASES = {
    "viscosity": ["viscosity", "viscositynpas"],
    "pb": ["pb", "acbywtpb", "acbyweightpb", "acbywt"],
    "pbe": ["pbe", "effacpbe", "effectiveasphaltcontentpbe", "effectiveacpbe"],
    "gmm": ["gmm", "maxtheogmm", "maximumtheoreticalspecificgravitygmm"],
    "unit_weight": ["unitweight", "unitwtkgm3", "unitwt", "unitweightkgm3"],
    "va": ["va", "airvoids", "percentairvoids"],
    "p200": ["p200", "p200percentpassing", "passing200"],
    "p4": ["p4", "p4cumulativepercentretained"],
    "p38": ["p38", "p38cumulativepercentretained"],
    "p34": ["p34", "p34cumulativepercentretained"],
}

TARGET_ALIASES = {
    "stability": ["stability", "adjstabilitykn", "adjustedstability", "adjustedstabilitykn"],
    "flow": ["flow", "flowmm"],
    "itsm20": ["itsm20", "itsmmpa20deg", "itsm20deg"],
    "itsm30": ["itsm30", "itsmmpa30deg", "itsm30deg"],
}

DISPLAY_TARGET_NAMES = {
    "flow": "Flow",
    "stability": "Adjusted Stability",
    "itsm20": "ITSM-20°C",
    "itsm30": "ITSM-30°C",
}


# -----------------------------
# Utility Functions
# -----------------------------
def normalize_name(name: str) -> str:
    """Normalize a column/key name for robust matching."""
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def resolve_columns(df: pd.DataFrame, alias_dict: Dict[str, List[str]]) -> Dict[str, str]:
    """Resolve canonical names to actual dataframe columns using alias matching."""
    normalized_actual = {normalize_name(col): col for col in df.columns}
    mapping = {}

    for canonical, aliases in alias_dict.items():
        found = None
        for alias in aliases:
            alias_norm = normalize_name(alias)
            if alias_norm in normalized_actual:
                found = normalized_actual[alias_norm]
                break
        if found is None:
            raise ValueError(
                f"Could not find a column for '{canonical}'. "
                f"Accepted aliases: {aliases}\n"
                f"Available columns: {list(df.columns)}"
            )
        mapping[canonical] = found

    return mapping


def train_test_split_indices(n_samples: int, test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly split indices into train and test sets."""
    rng = np.random.default_rng(random_state)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    n_test = max(1, int(round(test_size * n_samples)))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return train_idx, test_idx


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Square Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def add_engineered_features(x_df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic feature engineering to improve modeling flexibility.

    Added features:
    - binder_to_air_void_ratio: pbe / va
    - gradation_balance: (p4 + p38 + p34) - p200
    """
    out = x_df.copy()
    out["binder_to_air_void_ratio"] = out["pbe"] / np.clip(out["va"], 1e-6, None)
    out["gradation_balance"] = (out["p4"] + out["p38"] + out["p34"]) - out["p200"]
    return out


def select_features_by_avg_correlation(
    x_train_df: pd.DataFrame,
    y_train_df: pd.DataFrame,
    top_k: int = 10,
) -> Tuple[List[str], Dict[str, float]]:
    """
    Basic feature selection:
    rank candidate inputs by average absolute Pearson correlation
    across all target outputs, then keep top_k features.
    """
    scores = {}
    for col in x_train_df.columns:
        x = x_train_df[col].to_numpy(dtype=float)
        col_scores = []
        x_std = np.std(x)
        for t_col in y_train_df.columns:
            y = y_train_df[t_col].to_numpy(dtype=float)
            y_std = np.std(y)
            if x_std < 1e-12 or y_std < 1e-12:
                corr = 0.0
            else:
                corr = np.corrcoef(x, y)[0, 1]
                if np.isnan(corr):
                    corr = 0.0
            col_scores.append(abs(float(corr)))
        scores[col] = float(np.mean(col_scores))

    ranked = sorted(scores, key=scores.get, reverse=True)
    selected = ranked[: min(top_k, len(ranked))]
    return selected, scores


# -----------------------------
# Fuzzy C-Means for Antecedent Generation
# -----------------------------
def fuzzy_c_means(
    X: np.ndarray,
    n_clusters: int,
    m: float = 2.0,
    max_iter: int = 200,
    tol: float = 1e-5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fuzzy c-means clustering.

    Returns:
    - centers: cluster centers (n_clusters, n_features)
    - U: membership matrix (n_samples, n_clusters)
    """
    eps = 1e-12
    n_samples, n_features = X.shape
    rng = np.random.default_rng(random_state)

    U = rng.random((n_samples, n_clusters))
    U = U / np.sum(U, axis=1, keepdims=True)

    for _ in range(max_iter):
        U_prev = U.copy()

        um = U ** m
        centers = (um.T @ X) / (np.sum(um, axis=0)[:, None] + eps)

        diff = X[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=2)) + eps

        exponent = 2.0 / (m - 1.0)
        ratio = (dist[:, :, None] / dist[:, None, :]) ** exponent
        U = 1.0 / (np.sum(ratio, axis=2) + eps)

        if np.linalg.norm(U - U_prev) < tol:
            break

    return centers, U


@dataclass
class Standardizer:
    mean_: np.ndarray
    std_: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_


# -----------------------------
# TSK Model (First-Order Sugeno)
# -----------------------------
class TSKModel:
    """
    First-order TSK fuzzy system.

    Rule form:
      IF x is close to cluster_r (Gaussian antecedents over features)
      THEN y_r = a_r0 + a_r1*x1 + ... + a_rn*xn

    Final output:
      y = sum_r( w_r_norm * y_r )
    """

    def __init__(
        self,
        n_rules: int = 6,
        fuzziness: float = 2.0,
        ridge_alpha: float = 1e-3,
        max_iter_fcm: int = 200,
        random_state: int = 42,
    ):
        self.n_rules = n_rules
        self.fuzziness = fuzziness
        self.ridge_alpha = ridge_alpha
        self.max_iter_fcm = max_iter_fcm
        self.random_state = random_state

        self.centers_: np.ndarray | None = None
        self.sigmas_: np.ndarray | None = None
        self.consequents_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TSKModel":
        eps = 1e-12

        centers, U = fuzzy_c_means(
            X,
            n_clusters=self.n_rules,
            m=self.fuzziness,
            max_iter=self.max_iter_fcm,
            random_state=self.random_state,
        )
        self.centers_ = centers
        self.sigmas_ = self._compute_rule_sigmas(X, U, centers, self.fuzziness)

        W = self._firing_strengths(X)
        Wn = W / (np.sum(W, axis=1, keepdims=True) + eps)

        Phi = self._build_design_matrix(X, Wn)

        n_params = Phi.shape[1]
        reg = self.ridge_alpha * np.eye(n_params)

        A = Phi.T @ Phi + reg
        b = Phi.T @ y

        try:
            theta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(A, b, rcond=None)[0]

        n_features = X.shape[1]
        self.consequents_ = theta.reshape(self.n_rules, n_features + 1)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.centers_ is None or self.sigmas_ is None or self.consequents_ is None:
            raise RuntimeError("Model is not fitted yet.")

        eps = 1e-12
        W = self._firing_strengths(X)
        Wn = W / (np.sum(W, axis=1, keepdims=True) + eps)

        X_aug = np.column_stack([np.ones(X.shape[0]), X])
        rule_outputs = X_aug @ self.consequents_.T
        y_pred = np.sum(Wn * rule_outputs, axis=1)
        return y_pred

    def _compute_rule_sigmas(
        self,
        X: np.ndarray,
        U: np.ndarray,
        centers: np.ndarray,
        m: float,
    ) -> np.ndarray:
        eps = 1e-6
        n_rules = centers.shape[0]
        n_features = X.shape[1]
        sigmas = np.zeros((n_rules, n_features), dtype=float)

        for r in range(n_rules):
            weights = U[:, r] ** m
            w_sum = np.sum(weights) + eps
            var = np.sum(weights[:, None] * (X - centers[r]) ** 2, axis=0) / w_sum
            sigmas[r] = np.sqrt(var + eps)

        return sigmas

    def _firing_strengths(self, X: np.ndarray) -> np.ndarray:
        eps = 1e-12
        diff = (X[:, None, :] - self.centers_[None, :, :]) / (self.sigmas_[None, :, :] + eps)
        mu = np.exp(-0.5 * (diff ** 2))
        w = np.prod(mu, axis=2)
        return w + eps

    def _build_design_matrix(self, X: np.ndarray, Wn: np.ndarray) -> np.ndarray:
        n_samples, n_features = X.shape
        X_aug = np.column_stack([np.ones(n_samples), X])

        blocks = []
        for r in range(self.n_rules):
            blocks.append(Wn[:, [r]] * X_aug)
        return np.hstack(blocks)


# -----------------------------
# Pipeline Functions
# -----------------------------
def load_and_preprocess_data(
    csv_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    top_k_features: int = 10,
) -> Dict[str, object]:
    """
    Step 1: Load data, resolve columns, engineer/select features, split train/test.
    """
    df_raw = pd.read_csv(Path(csv_path))

    input_col_map = resolve_columns(df_raw, INPUT_ALIASES)
    target_col_map = resolve_columns(df_raw, TARGET_ALIASES)

    required_actual_cols = list(input_col_map.values()) + list(target_col_map.values())
    df_num = df_raw.copy()
    for col in required_actual_cols:
        df_num[col] = pd.to_numeric(df_num[col], errors="coerce")

    before_rows = len(df_num)
    df_num = df_num.dropna(subset=required_actual_cols).reset_index(drop=True)
    dropped_rows = before_rows - len(df_num)

    if len(df_num) == 0:
        raise ValueError("No valid rows remain after removing missing/non-numeric values.")

    if dropped_rows > 0:
        print(f"Dropped {dropped_rows} invalid row(s) with missing/non-numeric values.")

    X_base = pd.DataFrame({k: df_num[v].astype(float) for k, v in input_col_map.items()})
    Y = pd.DataFrame({k: df_num[v].astype(float) for k, v in target_col_map.items()})

    X_all = add_engineered_features(X_base)

    train_idx, test_idx = train_test_split_indices(len(df_num), test_size=test_size, random_state=random_state)

    X_train_df = X_all.iloc[train_idx].reset_index(drop=True)
    X_test_df = X_all.iloc[test_idx].reset_index(drop=True)

    X_base_train_df = X_base.iloc[train_idx].reset_index(drop=True)
    X_base_test_df = X_base.iloc[test_idx].reset_index(drop=True)

    y_train_df = Y.iloc[train_idx].reset_index(drop=True)
    y_test_df = Y.iloc[test_idx].reset_index(drop=True)

    selected_features, feature_scores = select_features_by_avg_correlation(
        X_train_df, y_train_df, top_k=top_k_features
    )

    X_train_sel = X_train_df[selected_features].to_numpy(dtype=float)
    X_test_sel = X_test_df[selected_features].to_numpy(dtype=float)

    mean_ = X_train_sel.mean(axis=0)
    std_ = X_train_sel.std(axis=0)
    std_ = np.where(std_ < 1e-12, 1.0, std_)

    scaler = Standardizer(mean_=mean_, std_=std_)

    X_train = scaler.transform(X_train_sel)
    X_test = scaler.transform(X_test_sel)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train_df": y_train_df,
        "y_test_df": y_test_df,
        "selected_features": selected_features,
        "feature_scores": feature_scores,
        "scaler": scaler,
        "X_base_train_df": X_base_train_df,
        "X_base_test_df": X_base_test_df,
    }


def train_tsk_systems(
    X_train: np.ndarray,
    y_train_df: pd.DataFrame,
    n_rules: Union[int, Dict[str, int]] = 6,
    ridge_alpha: float = 1e-3,
    fuzziness: float = 2.0,
    random_state: int = 42,
) -> Dict[str, TSKModel]:
    """
    Step 2 + Step 3: Build and tune one TSK model per output.
    """
    models: Dict[str, TSKModel] = {}

    for target in TARGETS:
        target_rules = n_rules[target] if isinstance(n_rules, dict) else n_rules
        model = TSKModel(
            n_rules=target_rules,
            fuzziness=fuzziness,
            ridge_alpha=ridge_alpha,
            random_state=random_state,
        )
        model.fit(X_train, y_train_df[target].to_numpy(dtype=float))
        models[target] = model

    return models


def evaluate_models(
    models: Dict[str, TSKModel],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train_df: pd.DataFrame,
    y_test_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Step 4: Calculate RMSE for each target on train and test sets.
    """
    rows = []

    order = ["flow", "stability", "itsm20", "itsm30"]
    for target in order:
        model = models[target]
        y_train_true = y_train_df[target].to_numpy(dtype=float)
        y_test_true = y_test_df[target].to_numpy(dtype=float)

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        rows.append(
            {
                "Output": DISPLAY_TARGET_NAMES[target],
                "RMSE_Train": rmse(y_train_true, y_train_pred),
                "RMSE_Test": rmse(y_test_true, y_test_pred),
            }
        )

    results = pd.DataFrame(rows)
    return results


def _single_row_to_base_df(new_input: Union[Dict[str, float], List[float], np.ndarray, Tuple[float, ...]]) -> pd.DataFrame:
    """
    Convert a user single-row input to canonical base feature dataframe.

    Accepted formats:
    - dict: keys can be canonical keys or common aliases
    - list/tuple/np.ndarray: must be length 10 in BASE_INPUTS order
    """
    if isinstance(new_input, dict):
        key_map = {normalize_name(k): v for k, v in new_input.items()}

        resolved = {}
        for feature in BASE_INPUTS:
            aliases = INPUT_ALIASES[feature]
            found = None
            for alias in aliases + [feature]:
                alias_norm = normalize_name(alias)
                if alias_norm in key_map:
                    found = float(key_map[alias_norm])
                    break
            if found is None:
                raise ValueError(
                    f"Missing input for '{feature}'. Provide all 10 base features: {BASE_INPUTS}."
                )
            resolved[feature] = found

        return pd.DataFrame([resolved])

    arr = np.asarray(new_input, dtype=float).ravel()
    if arr.size != len(BASE_INPUTS):
        raise ValueError(
            f"Single-row array/list input must have {len(BASE_INPUTS)} values in this order: {BASE_INPUTS}"
        )

    return pd.DataFrame([dict(zip(BASE_INPUTS, arr))])


def predict_single_new_sample(
    models: Dict[str, TSKModel],
    preprocess_artifacts: Dict[str, object],
    new_input: Union[Dict[str, float], List[float], np.ndarray, Tuple[float, ...]],
) -> Dict[str, float]:
    """
    Step 5: End-user inference for one new row of 10 inputs.

    Prints and returns predictions for:
    - Adjusted Stability
    - Flow
    - ITSM-20°C
    - ITSM-30°C
    """
    base_df = _single_row_to_base_df(new_input)
    engineered_df = add_engineered_features(base_df)

    selected_features = preprocess_artifacts["selected_features"]
    scaler: Standardizer = preprocess_artifacts["scaler"]

    x_sel = engineered_df[selected_features].to_numpy(dtype=float)
    x_scaled = scaler.transform(x_sel)

    prediction = {
        "Adjusted Stability": float(models["stability"].predict(x_scaled)[0]),
        "Flow": float(models["flow"].predict(x_scaled)[0]),
        "ITSM-20°C": float(models["itsm20"].predict(x_scaled)[0]),
        "ITSM-30°C": float(models["itsm30"].predict(x_scaled)[0]),
    }

    pred_df = pd.DataFrame([prediction])
    print("\nSingle-row prediction:")
    print(pred_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    return prediction


# -----------------------------
# Main Script Execution
# -----------------------------
def _parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate TSK fuzzy systems for asphalt performance prediction."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the asphalt dataset CSV file (default: datasets/asphalt-dataset.csv).",
    )
    parser.add_argument(
        "--rules",
        type=int,
        default=None,
        help="Uniform number of fuzzy rules for all 4 outputs. "
        "If omitted, uses the tuned per-output configuration (Flow=6, Stability=4, ITSM20=4, ITSM30=10).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also print the RMSE comparison table across rule counts [2, 4, 6, 8, 10].",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for testing (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/test split and FCM initialization (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = _parse_args(argv)

    artifacts = load_and_preprocess_data(
        csv_path=args.data,
        test_size=args.test_size,
        random_state=args.seed,
        top_k_features=10,
    )

    print(f"Dataset loaded from: {args.data}")
    print("Selected features after engineering/selection:")
    print(artifacts["selected_features"])

    if args.compare:
        comparison_rows = []
        for n_rules in [2, 4, 6, 8, 10]:
            sweep_models = train_tsk_systems(
                X_train=artifacts["X_train"],
                y_train_df=artifacts["y_train_df"],
                n_rules=n_rules,
                ridge_alpha=1e-3,
                fuzziness=2.0,
                random_state=args.seed,
            )
            sweep_df = evaluate_models(
                models=sweep_models,
                X_train=artifacts["X_train"],
                X_test=artifacts["X_test"],
                y_train_df=artifacts["y_train_df"],
                y_test_df=artifacts["y_test_df"],
            )
            sweep_df.insert(0, "Rules", n_rules)
            comparison_rows.append(sweep_df)

        print("\nRMSE Comparison by Number of Rules (Train/Test):")
        print(
            pd.concat(comparison_rows, ignore_index=True).to_string(
                index=False, float_format=lambda v: f"{v:.4f}"
            )
        )

    rule_config: Union[int, Dict[str, int]] = (
        args.rules if args.rules is not None else BEST_RULES_CONFIG
    )
    models = train_tsk_systems(
        X_train=artifacts["X_train"],
        y_train_df=artifacts["y_train_df"],
        n_rules=rule_config,
        ridge_alpha=1e-3,
        fuzziness=2.0,
        random_state=args.seed,
    )

    results = evaluate_models(
        models=models,
        X_train=artifacts["X_train"],
        X_test=artifacts["X_test"],
        y_train_df=artifacts["y_train_df"],
        y_test_df=artifacts["y_test_df"],
    )
    results.insert(
        1,
        "Rules",
        [models[t].n_rules for t in ["flow", "stability", "itsm20", "itsm30"]],
    )

    print("\nRMSE Evaluation (Train/Test):")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Example single-row inference using first training sample base features.
    demo_input = artifacts["X_base_train_df"].iloc[0].to_dict()
    predict_single_new_sample(models, artifacts, demo_input)


if __name__ == "__main__":
    main()


# =====================================================================
# HOW TO RUN THIS SCRIPT
# =====================================================================
# 1) Make sure Python 3.9+ is installed.
# 2) Install required packages:
#       pip install -r requirements.txt
# 3) Run from the repository root (loads datasets/asphalt-dataset.csv):
#       python src/tsk_asphalt_system.py
#    Optional flags:
#       python src/tsk_asphalt_system.py --compare
#       python src/tsk_asphalt_system.py --rules 6
# 4) The script will:
#    - Load and preprocess the dataset
#    - Engineer/select features
#    - Train 4 separate TSK fuzzy systems
#    - Print train/test RMSE table
#    - Run one example single-row prediction
#
# For your own single-row inference in code:
#    - Build a dict with the 10 base inputs
#    - Call: predict_single_new_sample(models, artifacts, your_input_dict)
#
# Required 10 base input order for list/array input:
# [viscosity, pb, pbe, gmm, unit_weight, va, p200, p4, p38, p34]
# =====================================================================
