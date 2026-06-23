"""Bộ tái xếp hạng nâng cao dùng LightGBM cho gợi ý hai giai đoạn.

Nâng cấp so với gbm_reranker.py (sklearn GradientBoosting):
    1. LightGBM nhanh hơn 10-100x trên dataset lớn
    2. Hỗ trợ categorical features gốc
    3. Tốt hơn cho sparse/high-cardinality features
    4. SHAP explainability tích hợp

Nếu LightGBM chưa cài, fallback về sklearn GradientBoosting.

Module này cũng tích hợp feature engineering nâng cao:
    - Cross features (user × item)
    - Score ensemble features (ALS + SVD + ItemCF)
    - Temporal features
    - Popularity-weighted features

Mẫu sử dụng:
    model = train_reranker_lgbm(train_df, feature_columns)
    scores = score_candidates_lgbm(model, test_df)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

from sklearn.ensemble import GradientBoostingClassifier


# =====================================================================
# Model container
# =====================================================================

@dataclass
class LGBMRerankerModel:
    """Bộ chứa cho bộ tái xếp hạng LightGBM đã huấn luyện.

    Attributes
    ----------
    model : LGBMClassifier hoặc GradientBoostingClassifier
        Model đã train.
    feature_columns : list[str]
        Tên các cột feature đã sử dụng.
    feature_importances : dict[str, float]
        Feature importance scores.
    is_lightgbm : bool
        True nếu dùng LightGBM, False nếu fallback sklearn.
    """
    model: object
    feature_columns: list
    feature_importances: dict = field(default_factory=dict)
    is_lightgbm: bool = True


# =====================================================================
# Feature Engineering
# =====================================================================

def engineer_features(
    feat_df: pd.DataFrame,
    train_matrix=None,
) -> pd.DataFrame:
    """Tạo các features nâng cao cho GBM reranker.

    Features mới bao gồm:

    1. Score ratio features:
       - als_score_rank_ratio: score / rank (items có score cao + rank cao = tốt)
       - score_agreement: ALS và ItemCF đồng ý hay không?

    2. Popularity-relative features:
       - item_popularity_log: log(popularity) — giảm skewness
       - popularity_ratio: item_pop / user_interactions — tỷ lệ tương đối

    3. Cross features:
       - user_item_pop_interaction: user_interactions × item_popularity_log

    Tham số
    ----------
    feat_df : pd.DataFrame
        DataFrame có sẵn các cột cơ bản (als_score, als_rank, etc.)

    Trả về
    -------
    pd.DataFrame
        DataFrame đã thêm features mới.
    """
    df = feat_df.copy()

    # ---- Score/Rank features ----
    # ALS score/rank ratio: item có score cao mà rank cũng cao → confident pick
    if "als_score" in df.columns and "als_rank" in df.columns:
        df["als_score_rank_ratio"] = df["als_score"] / (df["als_rank"] + 1)

    # ItemCF score/rank ratio
    if "itemcf_score" in df.columns and "itemcf_rank" in df.columns:
        df["itemcf_score_rank_ratio"] = df["itemcf_score"] / (df["itemcf_rank"] + 1)

    # Score agreement: cả ALS và ItemCF đều rank cao → dấu hiệu tốt
    if "als_rank" in df.columns and "itemcf_rank" in df.columns:
        df["rank_agreement"] = np.abs(df["als_rank"] - df["itemcf_rank"])
        df["min_rank"] = np.minimum(df["als_rank"], df["itemcf_rank"])
        df["max_rank"] = np.maximum(df["als_rank"], df["itemcf_rank"])

    # Score sum/max: ensemble signals
    if "als_score" in df.columns and "itemcf_score" in df.columns:
        df["score_sum"] = df["als_score"] + df["itemcf_score"]
        df["score_max"] = np.maximum(df["als_score"], df["itemcf_score"])
        # Nếu cả 2 model đều cho score > 0 → confidence cao
        df["both_positive"] = ((df["als_score"] > 0) & (df["itemcf_score"] > 0)).astype(np.float32)

    # ---- Popularity features ----
    if "item_popularity" in df.columns:
        df["item_popularity_log"] = np.log1p(df["item_popularity"])

        if "user_interactions" in df.columns:
            # Tỷ lệ popularity/user_activity: item phổ biến so với mức active của user
            df["popularity_ratio"] = df["item_popularity_log"] / (df["user_interactions"] + 1)

            # Cross feature: user active × item popular
            df["user_item_pop_cross"] = df["user_interactions"] * df["item_popularity_log"]

    # ---- User activity features ----
    if "user_interactions" in df.columns:
        df["user_interactions_log"] = np.log1p(df["user_interactions"])

    # ---- SVD score nếu có ----
    if "svd_score" in df.columns:
        if "als_score" in df.columns:
            df["svd_als_diff"] = df["svd_score"] - df["als_score"]

    # Fill NaN
    for col in df.columns:
        if df[col].dtype in [np.float64, np.float32, np.int32, np.int64]:
            df[col] = df[col].fillna(0.0)

    return df


# =====================================================================
# Training
# =====================================================================

def train_reranker_lgbm(
    train_df: pd.DataFrame,
    feature_columns: Sequence[str],
    label_column: str = "label",
    random_state: int = 42,
    lgbm_params: Optional[Dict] = None,
) -> LGBMRerankerModel:
    """Huấn luyện bộ tái xếp hạng LightGBM (hoặc sklearn fallback).

    Tham số
    ----------
    train_df : pd.DataFrame
        DataFrame chứa features và label.
    feature_columns : Sequence[str]
        Tên các cột feature.
    label_column : str
        Tên cột label (0/1).
    random_state : int
        Random seed.
    lgbm_params : dict | None
        Custom LightGBM hyperparameters. None = dùng defaults tốt.

    Trả về
    -------
    LGBMRerankerModel
    """
    x = train_df[list(feature_columns)].to_numpy(dtype=np.float32, copy=False)
    y = train_df[label_column].to_numpy(dtype=np.int32, copy=False)

    if LIGHTGBM_AVAILABLE:
        # LightGBM với hyperparameters đã tuned cho ranking
        default_params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "n_estimators": 300,
            "max_depth": 7,
            "num_leaves": 63,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_samples": 20,
            "reg_alpha": 0.1,       # L1 regularization
            "reg_lambda": 1.0,      # L2 regularization
            "random_state": random_state,
            "verbose": -1,
            "n_jobs": -1,
        }

        if lgbm_params:
            default_params.update(lgbm_params)

        model = lgb.LGBMClassifier(**default_params)
        model.fit(x, y)

        importances = dict(zip(
            list(feature_columns),
            model.feature_importances_.tolist(),
        ))

        return LGBMRerankerModel(
            model=model,
            feature_columns=list(feature_columns),
            feature_importances=importances,
            is_lightgbm=True,
        )
    else:
        print("Warning: LightGBM not installed. Falling back to sklearn GBM.")
        model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            random_state=random_state,
        )
        model.fit(x, y)

        importances = dict(zip(
            list(feature_columns),
            model.feature_importances_.tolist(),
        ))

        return LGBMRerankerModel(
            model=model,
            feature_columns=list(feature_columns),
            feature_importances=importances,
            is_lightgbm=False,
        )


# =====================================================================
# Scoring
# =====================================================================

def score_candidates_lgbm(
    model: LGBMRerankerModel,
    candidates_df: pd.DataFrame,
) -> np.ndarray:
    """Trả về điểm số xếp hạng lại cho các ứng cử viên.

    Đầu ra là xác suất dự đoán class=1 (positive interaction).
    """
    x = candidates_df[model.feature_columns].to_numpy(dtype=np.float32, copy=False)
    proba = model.model.predict_proba(x)
    return proba[:, 1]


# =====================================================================
# SHAP Explainability
# =====================================================================

def explain_with_shap(
    model: LGBMRerankerModel,
    sample_df: pd.DataFrame,
    output_path: Optional[str] = None,
    max_display: int = 15,
):
    """Tạo SHAP summary plot để giải thích feature importance.

    SHAP (SHapley Additive exPlanations) cho biết mỗi feature đóng góp
    bao nhiêu vào prediction, theo hướng positive hay negative.

    Cần cài: pip install shap
    """
    try:
        import shap
    except ImportError:
        print("Warning: shap not installed. Run: pip install shap")
        return None

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed.")
        return None

    x = sample_df[model.feature_columns].to_numpy(dtype=np.float32, copy=False)

    if model.is_lightgbm:
        explainer = shap.TreeExplainer(model.model)
    else:
        explainer = shap.TreeExplainer(model.model)

    shap_values = explainer.shap_values(x)

    # Nếu binary classification, lấy class 1
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_values = shap_values[1]

    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_values,
        features=x,
        feature_names=model.feature_columns,
        max_display=max_display,
        show=False,
    )
    plt.title("SHAP Feature Importance — GBM Reranker", pad=15)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"SHAP plot saved: {output_path}")
    plt.close()

    return shap_values
