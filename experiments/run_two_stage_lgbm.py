"""Gợi ý hai giai đoạn nâng cao: ALS + SVD + ItemCF → LightGBM re-ranking.

Nâng cấp so với run_two_stage_gbm.py:
    1. Sử dụng LightGBM thay sklearn GradientBoosting (nhanh hơn 10-100x)
    2. Feature engineering nâng cao (cross features, score ratios, etc.)
    3. Kết hợp scores từ cả 3 models: ALS + SVD + ItemCF
    4. SHAP explainability
    5. Detailed evaluation report

Chạy: python experiments/run_two_stage_lgbm.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (
    item_coverage_at_k,
    map_at_k,
    ndcg_at_k,
    recall_at_k,
)
from models.lgbm_reranker import (
    engineer_features,
    explain_with_shap,
    score_candidates_lgbm,
    train_reranker_lgbm,
)

EVAL_K = [10, 20, 50, 100, 200]


def _make_pred_dict(rec_df: pd.DataFrame) -> Dict[int, List[int]]:
    y_pred: Dict[int, List[int]] = {}
    for row in rec_df.itertuples(index=False):
        y_pred.setdefault(int(row.user_id), []).append(int(row.video_id))
    return y_pred


def _evaluate_multi_k(
    y_true: Dict[int, int],
    y_pred: Dict[int, List[int]],
    eval_k_list: List[int],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in eval_k_list:
        out[f"recall@{k}"] = recall_at_k(y_true, y_pred, k)
        out[f"ndcg@{k}"] = ndcg_at_k(y_true, y_pred, k)
        out[f"map@{k}"] = map_at_k(y_true, y_pred, k)
        out[f"coverage@{k}"] = item_coverage_at_k(y_pred, k)
    return out


def _load_side_features():
    """Load side feature tables nếu có."""
    user_path = PROJECT_ROOT / "data/raw/user_features_pure.csv"
    video_basic_path = PROJECT_ROOT / "data/raw/video_features_basic_pure.csv"
    video_stat_path = PROJECT_ROOT / "data/raw/video_features_statistic_pure.csv"

    user_df = None
    item_df = None

    if user_path.exists():
        tmp = pd.read_csv(user_path)
        base_cols = [
            "is_lowactive_period", "is_live_streamer", "is_video_author",
            "follow_user_num", "fans_user_num", "friend_user_num", "register_days",
        ]
        onehot_cols = [c for c in tmp.columns if c.startswith("onehot_feat")]
        keep = ["user_id"] + [c for c in base_cols if c in tmp.columns] + onehot_cols
        user_df = tmp[keep].copy()

    if video_basic_path.exists() or video_stat_path.exists():
        parts = []
        if video_basic_path.exists():
            vb = pd.read_csv(video_basic_path)
            drop = {"author_id", "video_type", "upload_dt", "upload_type", "music_id", "tag"}
            vb = vb[[c for c in vb.columns if c not in drop]]
            parts.append(vb)
        if video_stat_path.exists():
            vs = pd.read_csv(video_stat_path)
            parts.append(vs)
        if parts:
            item_df = parts[0]
            for extra in parts[1:]:
                item_df = item_df.merge(extra, on="video_id", how="outer")

    return user_df, item_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Two-stage: ALS+SVD+ItemCF → LightGBM re-ranking.",
    )
    parser.add_argument("--train-matrix", type=Path,
                        default=PROJECT_ROOT / "data/processed/train_matrix.npz")
    parser.add_argument("--test-ground-truth", type=Path,
                        default=PROJECT_ROOT / "data/processed/test_ground_truth.json")
    parser.add_argument("--als-predictions", type=Path,
                        default=PROJECT_ROOT / "outputs/model_predictions/als_recommendations.parquet")
    parser.add_argument("--svd-predictions", type=Path,
                        default=PROJECT_ROOT / "outputs/model_predictions/svd_recommendations.parquet")
    parser.add_argument("--itemcf-predictions", type=Path,
                        default=PROJECT_ROOT / "outputs/model_predictions/itemcf_recommendations.parquet")
    parser.add_argument("--pred-dir", type=Path,
                        default=PROJECT_ROOT / "outputs/model_predictions")
    parser.add_argument("--eval-dir", type=Path,
                        default=PROJECT_ROOT / "outputs/evaluation/two_stage_lgbm")
    parser.add_argument("--model-dir", type=Path,
                        default=PROJECT_ROOT / "outputs/models")
    return parser.parse_args()


def _build_feature_table(
    train_matrix: sp.csr_matrix,
    y_true: Dict[int, int],
    als_df: pd.DataFrame,
    svd_df: pd.DataFrame | None,
    itemcf_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Xây dựng bảng features nâng cao cho LightGBM.

    So với phiên bản cũ, thêm:
    - SVD score + rank
    - Cross features
    - Engineered features
    """
    # Base: ALS candidates
    feat_df = als_df.rename(columns={"score": "als_score", "rank": "als_rank"}).copy()

    # Merge SVD scores
    if svd_df is not None and not svd_df.empty:
        tmp = svd_df.rename(columns={"score": "svd_score", "rank": "svd_rank"})[
            ["user_id", "video_id", "svd_score", "svd_rank"]
        ]
        feat_df = feat_df.merge(tmp, on=["user_id", "video_id"], how="left")
    else:
        feat_df["svd_score"] = np.nan
        feat_df["svd_rank"] = np.nan

    # Merge ItemCF scores
    if itemcf_df is not None and not itemcf_df.empty:
        tmp = itemcf_df.rename(columns={"score": "itemcf_score", "rank": "itemcf_rank"})[
            ["user_id", "video_id", "itemcf_score", "itemcf_rank"]
        ]
        feat_df = feat_df.merge(tmp, on=["user_id", "video_id"], how="left")
    else:
        feat_df["itemcf_score"] = np.nan
        feat_df["itemcf_rank"] = np.nan

    # User/item statistics
    train_csr = train_matrix.tocsr()
    user_interactions = np.diff(train_csr.indptr).astype(np.int32)
    item_popularity = np.asarray(train_csr.sum(axis=0)).ravel().astype(np.float32)

    feat_df["user_interactions"] = user_interactions[feat_df["user_id"].values]
    feat_df["item_popularity"] = item_popularity[feat_df["video_id"].values]

    # Fill NaN
    for col in ["svd_score", "svd_rank", "itemcf_score", "itemcf_rank"]:
        default = 0.0 if "score" in col else 999.0
        feat_df[col] = feat_df[col].fillna(default)

    # Side features
    user_side, item_side = _load_side_features()

    user_map_path = PROJECT_ROOT / "data/processed/user_map.json"
    item_map_path = PROJECT_ROOT / "data/processed/item_map.json"

    if user_side is not None and user_map_path.exists():
        with open(user_map_path) as f:
            user_map = {int(k): int(v) for k, v in json.load(f).items()}
        user_side = user_side.copy()
        user_side["user_index"] = user_side["user_id"].astype(int).map(user_map)
        user_side = user_side.dropna(subset=["user_index"])
        user_side["user_index"] = user_side["user_index"].astype(int)
        rename = {c: f"user_{c}" for c in user_side.columns if c not in {"user_id", "user_index"}}
        user_side = user_side.rename(columns=rename)
        feat_df = feat_df.merge(user_side.drop(columns=["user_id"]),
                                left_on="user_id", right_on="user_index", how="left")
        feat_df.drop(columns=["user_index"], inplace=True)

    if item_side is not None and item_map_path.exists():
        with open(item_map_path) as f:
            item_map = {int(k): int(v) for k, v in json.load(f).items()}
        item_side = item_side.copy()
        item_side["item_index"] = item_side["video_id"].astype(int).map(item_map)
        item_side = item_side.dropna(subset=["item_index"])
        item_side["item_index"] = item_side["item_index"].astype(int)
        rename = {c: f"item_{c}" for c in item_side.columns if c not in {"video_id", "item_index"}}
        item_side = item_side.rename(columns=rename)
        feat_df = feat_df.merge(item_side.drop(columns=["video_id"]),
                                left_on="video_id", right_on="item_index", how="left")
        feat_df.drop(columns=["item_index"], inplace=True)

    # Fill remaining NaN in side features
    side_cols = [c for c in feat_df.columns if c.startswith("user_") or c.startswith("item_")]
    if side_cols:
        feat_df[side_cols] = feat_df[side_cols].fillna(0.0)

    # Engineer advanced features
    feat_df = engineer_features(feat_df, train_matrix)

    # Label
    gt_arr = np.array([y_true.get(int(u), -1) for u in feat_df["user_id"].values])
    feat_df["label"] = (feat_df["video_id"].values == gt_arr).astype(np.int32)

    return feat_df


def main():
    args = parse_args()
    args.pred_dir.mkdir(parents=True, exist_ok=True)
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Two-Stage LightGBM Re-Ranking (Enhanced)")
    print("=" * 60)

    # 1. Load data
    print("\n[1/5] Loading data...")
    train_matrix = sp.load_npz(args.train_matrix).tocsr()

    with open(args.test_ground_truth) as f:
        gt_raw = json.load(f)
    y_true: Dict[int, int] = {int(k): int(v) for k, v in gt_raw.items()}

    # Load predictions
    def _load_parquet_or_csv(path: Path) -> pd.DataFrame | None:
        if not path.exists():
            print(f"  Warning: {path.name} not found")
            return None
        if str(path).endswith(".parquet"):
            return pd.read_parquet(path)
        return pd.read_csv(path)

    als_df = _load_parquet_or_csv(args.als_predictions)
    svd_df = _load_parquet_or_csv(args.svd_predictions)
    itemcf_df = _load_parquet_or_csv(args.itemcf_predictions)

    if als_df is None:
        print("ERROR: ALS predictions required. Run run_als.py first.")
        return

    print(f"  ALS candidates: {len(als_df)}")
    if svd_df is not None:
        print(f"  SVD scores: {len(svd_df)}")
    if itemcf_df is not None:
        print(f"  ItemCF scores: {len(itemcf_df)}")

    # 2. Build feature table
    print("\n[2/5] Building feature table...")
    t0 = time.time()
    feat_df = _build_feature_table(train_matrix, y_true, als_df, svd_df, itemcf_df)
    print(f"  Feature table: {feat_df.shape[0]} rows × {feat_df.shape[1]} cols")
    print(f"  Positive rate: {feat_df['label'].mean():.6f}")
    print(f"  Build time: {time.time() - t0:.1f}s")

    # 3. Train LightGBM
    print("\n[3/5] Training LightGBM reranker...")
    base_cols = [
        "als_score", "als_rank",
        "svd_score", "svd_rank",
        "itemcf_score", "itemcf_rank",
        "user_interactions", "item_popularity",
    ]

    # Auto-detect additional numeric features
    extra_cols = [
        c for c in feat_df.columns
        if (c.startswith("user_") or c.startswith("item_")
            or c in {"als_score_rank_ratio", "itemcf_score_rank_ratio",
                      "rank_agreement", "min_rank", "max_rank",
                      "score_sum", "score_max", "both_positive",
                      "item_popularity_log", "popularity_ratio",
                      "user_item_pop_cross", "user_interactions_log",
                      "svd_als_diff"})
        and np.issubdtype(feat_df[c].dtype, np.number)
    ]

    feature_cols = base_cols + sorted(set(extra_cols) - set(base_cols))
    # Filter to actually existing columns
    feature_cols = [c for c in feature_cols if c in feat_df.columns]

    print(f"  Features ({len(feature_cols)}): {feature_cols[:10]}...")

    t0 = time.time()
    model = train_reranker_lgbm(
        train_df=feat_df,
        feature_columns=feature_cols,
        label_column="label",
        random_state=42,
    )
    print(f"  Training time: {time.time() - t0:.1f}s")
    print(f"  Using: {'LightGBM' if model.is_lightgbm else 'sklearn GBM (fallback)'}")

    # 4. Re-rank candidates
    print("\n[4/5] Re-ranking candidates...")
    feat_df["lgbm_score"] = score_candidates_lgbm(model, feat_df)

    max_k = max(EVAL_K)
    print("  Vectorizing candidate ranking (highly optimized)...")
    t_rank = time.time()
    
    # Sort by user_id and lgbm_score descending
    feat_df = feat_df.sort_values(["user_id", "lgbm_score"], ascending=[True, False])
    # Get top K for each user using vectorized groupby.head
    top_df = feat_df.groupby("user_id").head(max_k).copy()
    # Compute rank for each item per user
    top_df["rank"] = top_df.groupby("user_id").cumcount() + 1
    
    # Select and rename columns
    rec_df = top_df[["user_id", "video_id", "lgbm_score", "rank"]].rename(columns={"lgbm_score": "score"}).copy()
    print(f"  Ranking time: {time.time() - t_rank:.1f}s")

    # 5. Evaluate and save
    print("\n[5/5] Evaluating and saving...")
    y_pred = _make_pred_dict(rec_df)
    metrics = _evaluate_multi_k(y_true, y_pred, EVAL_K)

    # Save predictions
    pred_path = args.pred_dir / "two_stage_lgbm_recommendations.parquet"
    rec_df.to_parquet(pred_path, index=False)

    # Save metrics
    metrics_path = args.eval_dir / "two_stage_lgbm_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save feature importances
    fi_path = args.eval_dir / "lgbm_feature_importances.json"
    sorted_fi = dict(sorted(model.feature_importances.items(), key=lambda x: -x[1]))
    with open(fi_path, "w") as f:
        json.dump(sorted_fi, f, indent=2)

    # Save model
    model_path = args.model_dir / "two_stage_lgbm_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    # SHAP plot
    try:
        sample = feat_df.sample(n=min(1000, len(feat_df)), random_state=42)
        explain_with_shap(
            model, sample,
            output_path=str(args.eval_dir / "lgbm_shap_summary.png"),
        )
    except Exception as e:
        print(f"  SHAP plot skipped: {e}")

    # Print results
    print("\n" + "=" * 60)
    print("Two-Stage LightGBM Results")
    print("=" * 60)
    for k in EVAL_K:
        print(
            f"  K={k:3d} | Recall: {metrics[f'recall@{k}']:.4f} | "
            f"NDCG: {metrics[f'ndcg@{k}']:.4f} | "
            f"MAP: {metrics[f'map@{k}']:.4f}"
        )

    print(f"\n  Top 5 features:")
    for feat, imp in list(sorted_fi.items())[:5]:
        print(f"    {feat:30s}: {imp:.1f}")

    print(f"\n  Predictions: {pred_path}")
    print(f"  Metrics: {metrics_path}")
    print(f"  Feature importances: {fi_path}")
    print(f"  Model: {model_path}")


if __name__ == "__main__":
    main()
