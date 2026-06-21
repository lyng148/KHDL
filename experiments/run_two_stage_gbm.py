"""Gợi ý hai giai đoạn với ALS + tái xếp hạng gradient boosting.

Giai đoạn 1 (đã được triển khai ở nơi khác):
    - ALS tạo các mục ứng cử viên top-K cho mỗi người dùng từ ma trận
      tương tác ẩn (train_matrix.npz).

Giai đoạn 2 (script này):
    - Xây dựng bảng đặc trưng cho mỗi ứng cử viên (user, item) sử dụng:
        * Điểm số và thứ hạng ALS.
        * Điểm số và thứ hạng ItemCF (nếu có).
        * Số lượng tương tác của người dùng.
        * Độ phổ biến của mục.
    - Huấn luyện một GradientBoostingClassifier để dự đoán xem một ứng cử viên
      có phải là mục dữ liệu thực tế (ground-truth) bị giữ lại hay không (label = 1).
    - Tái xếp hạng các ứng cử viên ALS theo điểm số GBM.
    - Đánh giá Recall@K / HitRate@K / NDCG@K / MAP@K và lưu trữ kết quả đầu ra.

Điều này không làm thay đổi triển khai ALS; nó chỉ tiêu thụ các
đầu ra ALS và ItemCF hiện có.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.gbm_reranker import GBMRerankerModel, score_candidates, train_reranker


EVAL_K = [10, 20, 50, 100, 200]


def recall_at_k(y_true: Dict[int, int], y_pred: Dict[int, List[int]], k: int) -> float:
    vals = []
    for user, item in y_true.items():
        preds = y_pred.get(user, [])[:k]
        vals.append(1.0 if item in preds else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def hit_rate_at_k(y_true: Dict[int, int], y_pred: Dict[int, List[int]], k: int) -> float:
    return recall_at_k(y_true, y_pred, k)


def ndcg_at_k(y_true: Dict[int, int], y_pred: Dict[int, List[int]], k: int) -> float:
    vals = []
    for user, item in y_true.items():
        preds = y_pred.get(user, [])[:k]
        if item in preds:
            rank = preds.index(item) + 1
            vals.append(1.0 / np.log2(rank + 1))
        else:
            vals.append(0.0)
    return float(np.mean(vals)) if vals else 0.0


def map_at_k(y_true: Dict[int, int], y_pred: Dict[int, List[int]], k: int) -> float:
    vals = []
    for user, item in y_true.items():
        preds = y_pred.get(user, [])[:k]
        if item in preds:
            rank = preds.index(item) + 1
            vals.append(1.0 / rank)
        else:
            vals.append(0.0)
    return float(np.mean(vals)) if vals else 0.0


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
        out[f"hit_rate@{k}"] = hit_rate_at_k(y_true, y_pred, k)
        out[f"ndcg@{k}"] = ndcg_at_k(y_true, y_pred, k)
        out[f"map@{k}"] = map_at_k(y_true, y_pred, k)
    return out


def _load_side_feature_tables() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Tải các bảng đặc trưng phụ của người dùng và mục nếu có.

    Hàm này được thiết kế thận trọng:
    - Nó chỉ lấy các cột số / đã được mã hóa có ích
      rộng rãi cho việc xếp hạng (không có ID thô hoặc dải chuỗi).
    - Nó trả về None nếu thiếu tệp để đường ống chính có thể
      tự động quay về tập đặc trưng hiện có.
    """
    user_path = PROJECT_ROOT / "data/raw/user_features_pure.csv"
    video_basic_path = PROJECT_ROOT / "data/raw/video_features_basic_pure.csv"
    video_stat_path = PROJECT_ROOT / "data/raw/video_features_statistic_pure.csv"

    user_df: pd.DataFrame | None
    item_df: pd.DataFrame | None

    if user_path.exists():
        tmp = pd.read_csv(user_path)

        # Chỉ giữ các cột kiểu số / one-hot.
        base_user_numeric = [
            "is_lowactive_period",
            "is_live_streamer",
            "is_video_author",
            "follow_user_num",
            "fans_user_num",
            "friend_user_num",
            "register_days",
        ]
        onehot_cols = [c for c in tmp.columns if c.startswith("onehot_feat")]
        keep_cols = ["user_id"] + [c for c in base_user_numeric if c in tmp.columns] + onehot_cols
        user_df = tmp[keep_cols].copy()
    else:
        user_df = None

    if video_basic_path.exists() or video_stat_path.exists():
        parts: list[pd.DataFrame] = []
        if video_basic_path.exists():
            vb = pd.read_csv(video_basic_path)
            # Bỏ các ID có lực lượng (cardinality) cao và các cột chuỗi; giữ các đặc trưng số cơ bản.
            drop_cols = {"author_id", "video_type", "upload_dt", "upload_type", "music_id", "tag"}
            vb = vb[[c for c in vb.columns if c not in drop_cols]]
            parts.append(vb)
        if video_stat_path.exists():
            vs = pd.read_csv(video_stat_path)
            parts.append(vs)

        if parts:
            item_df = parts[0]
            for extra in parts[1:]:
                item_df = item_df.merge(extra, on="video_id", how="outer")
        else:
            item_df = None
    else:
        item_df = None

    return user_df, item_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Two-stage recommendation: ALS candidates + GBM re-ranking.",
    )
    parser.add_argument(
        "--train-matrix",
        type=Path,
        default=PROJECT_ROOT / "data/processed/train_matrix.npz",
    )
    parser.add_argument(
        "--test-ground-truth",
        type=Path,
        default=PROJECT_ROOT / "data/processed/test_ground_truth.json",
    )
    parser.add_argument(
        "--als-predictions",
        type=Path,
        default=PROJECT_ROOT / "outputs/model_predictions/als_recommendations.parquet",
    )
    parser.add_argument(
        "--itemcf-predictions",
        type=Path,
        default=PROJECT_ROOT / "outputs/model_predictions/itemcf_recommendations.parquet",
    )
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/model_predictions",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/evaluation/two_stage_gbm",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/models",
    )
    return parser.parse_args()


def _build_feature_table(
    train_matrix: sp.csr_matrix,
    y_true: Dict[int, int],
    als_df: pd.DataFrame,
    itemcf_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Xây dựng bảng đặc trưng cho GBM từ ALS, ItemCF và các đặc trưng phụ."""
    als_df = als_df.copy()
    als_df.rename(columns={"score": "als_score", "rank": "als_rank"}, inplace=True)

    # Hợp nhất điểm số ItemCF nếu có.
    if itemcf_df is not None and not itemcf_df.empty:
        tmp = itemcf_df.rename(columns={"score": "itemcf_score", "rank": "itemcf_rank"})[
            ["user_id", "video_id", "itemcf_score", "itemcf_rank"]
        ]
        feat_df = als_df.merge(tmp, on=["user_id", "video_id"], how="left")
    else:
        feat_df = als_df.copy()
        feat_df["itemcf_score"] = np.nan
        feat_df["itemcf_rank"] = np.nan

    # Thống kê cấp độ người dùng/mục từ ma trận tương tác.
    train_matrix = train_matrix.tocsr()
    user_interactions = np.diff(train_matrix.indptr).astype(np.int32)
    item_popularity = np.asarray(train_matrix.sum(axis=0)).ravel().astype(np.float32)

    feat_df["user_interactions"] = user_interactions[feat_df["user_id"].values]
    feat_df["item_popularity"] = item_popularity[feat_df["video_id"].values]

    # Điền bất kỳ giá trị ItemCF nào bị thiếu bằng các giá trị mặc định trung tính.
    feat_df["itemcf_score"] = feat_df["itemcf_score"].fillna(0.0)
    feat_df["itemcf_rank"] = feat_df["itemcf_rank"].fillna(999.0)

    # ------------------------------------------------------------------
    # Nối các đặc trưng phụ của người dùng / mục từ các bảng KuaiRand (nếu có).
    # Chúng tôi ánh xạ các ID gốc sang chỉ mục ma trận qua user_map/item_map và
    # sau đó hợp nhất theo các chỉ mục đó để ALS, ItemCF và GBM luôn nhất quán.
    # ------------------------------------------------------------------
    user_side, item_side = _load_side_feature_tables()

    # Tải ánh xạ từ id gốc -> chỉ mục ma trận.
    user_map_path = PROJECT_ROOT / "data/processed/user_map.json"
    item_map_path = PROJECT_ROOT / "data/processed/item_map.json"

    user_map: Dict[int, int] | None = None
    item_map: Dict[int, int] | None = None

    if user_side is not None and user_map_path.exists():
        with open(user_map_path, "r") as f:
            raw = json.load(f)
        user_map = {int(k): int(v) for k, v in raw.items()}

        user_side = user_side.copy()
        user_side["user_index"] = (
            user_side["user_id"].astype(int).map(user_map)  # type: ignore[arg-type]
        )
        user_side = user_side.dropna(subset=["user_index"])
        user_side["user_index"] = user_side["user_index"].astype(int)

        # Thêm tiền tố vào các cột đặc trưng để làm rõ.
        rename_cols = {
            c: f"user_{c}"
            for c in user_side.columns
            if c not in {"user_id", "user_index"}
        }
        user_side = user_side.rename(columns=rename_cols)

        feat_df = feat_df.merge(
            user_side.drop(columns=["user_id"]),
            left_on="user_id",
            right_on="user_index",
            how="left",
        )
        feat_df.drop(columns=["user_index"], inplace=True)

    if item_side is not None and item_map_path.exists():
        with open(item_map_path, "r") as f:
            raw = json.load(f)
        item_map = {int(k): int(v) for k, v in raw.items()}

        item_side = item_side.copy()
        item_side["item_index"] = (
            item_side["video_id"].astype(int).map(item_map)  # type: ignore[arg-type]
        )
        item_side = item_side.dropna(subset=["item_index"])
        item_side["item_index"] = item_side["item_index"].astype(int)

        rename_cols = {
            c: f"item_{c}"
            for c in item_side.columns
            if c not in {"video_id", "item_index"}
        }
        item_side = item_side.rename(columns=rename_cols)

        feat_df = feat_df.merge(
            item_side.drop(columns=["video_id"]),
            left_on="video_id",
            right_on="item_index",
            how="left",
        )
        feat_df.drop(columns=["item_index"], inplace=True)

    # Điền bất kỳ giá trị NaN còn lại trong các đặc trưng phụ bằng các giá trị mặc định trung tính.
    side_feature_cols = [
        c for c in feat_df.columns if c.startswith("user_") or c.startswith("item_")
    ]
    if side_feature_cols:
        feat_df[side_feature_cols] = feat_df[side_feature_cols].fillna(0.0)

    # Nhãn: 1 nếu cặp (user, item) này là mục tiếp theo của dữ liệu thực tế (ground-truth).
    gt_arr = np.array([y_true.get(int(u), -1) for u in feat_df["user_id"].values])
    feat_df["label"] = (feat_df["video_id"].values == gt_arr).astype(np.int32)

    return feat_df


def main() -> None:
    args = parse_args()
    args.pred_dir.mkdir(parents=True, exist_ok=True)
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    train_matrix = sp.load_npz(args.train_matrix).tocsr()

    with open(args.test_ground_truth, "r") as f:
        gt_raw = json.load(f)
    y_true: Dict[int, int] = {int(k): int(v) for k, v in gt_raw.items()}

    if str(args.als_predictions).endswith(".parquet"):
        als_df = pd.read_parquet(args.als_predictions)
    else:
        als_df = pd.read_csv(args.als_predictions)

    itemcf_df: pd.DataFrame | None
    if args.itemcf_predictions.exists():
        if str(args.itemcf_predictions).endswith(".parquet"):
            itemcf_df = pd.read_parquet(args.itemcf_predictions)
        else:
            itemcf_df = pd.read_csv(args.itemcf_predictions)
    else:
        itemcf_df = None

    feat_df = _build_feature_table(train_matrix, y_true, als_df, itemcf_df)

    base_feature_cols = [
        "als_score",
        "als_rank",
        "itemcf_score",
        "itemcf_rank",
        "user_interactions",
        "item_popularity",
    ]

    # Tự động chọn các cột đặc trưng phụ kiểu số mà chúng ta đã thêm ở trên.
    side_feature_cols = [
        c
        for c in feat_df.columns
        if (c.startswith("user_") or c.startswith("item_"))
        and np.issubdtype(feat_df[c].dtype, np.number)
    ]

    feature_cols = base_feature_cols + sorted(side_feature_cols)

    model: GBMRerankerModel = train_reranker(
        train_df=feat_df,
        feature_columns=feature_cols,
        label_column="label",
        random_state=42,
    )

    # Tính điểm cho tất cả ứng cử viên và xây dựng danh sách gợi ý được xếp hạng lại.
    feat_df = feat_df.copy()
    feat_df["gbm_score"] = score_candidates(model, feat_df)

    rec_rows: list[dict[str, int | float]] = []
    max_k = max(EVAL_K)

    for user_id, group in feat_df.groupby("user_id"):
        group_sorted = group.sort_values("gbm_score", ascending=False)
        top = group_sorted.head(max_k)

        rank = 1
        for row in top.itertuples(index=False):
            rec_rows.append(
                {
                    "user_id": int(row.user_id),
                    "video_id": int(row.video_id),
                    "score": float(row.gbm_score),
                    "rank": rank,
                }
            )
            rank += 1

    rec_df = pd.DataFrame(rec_rows, columns=["user_id", "video_id", "score", "rank"])

    y_pred = _make_pred_dict(rec_df)
    metrics = _evaluate_multi_k(y_true, y_pred, EVAL_K)

    # Độ quan trọng của đặc trưng để giải thích mô hình.
    importances = dict(
        zip(model.feature_columns, model.gbm.feature_importances_.tolist()),
    )

    pred_path = args.pred_dir / "two_stage_gbm_recommendations.parquet"
    metrics_path = args.eval_dir / "two_stage_gbm_metrics.json"
    model_path = args.model_dir / "two_stage_gbm_model.pkl"
    fi_path = args.eval_dir / "two_stage_gbm_feature_importances.json"

    rec_df.to_parquet(pred_path, index=False)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    with open(fi_path, "w") as f:
        json.dump(importances, f, indent=2)

    # Lưu trữ lâu dài mô hình qua pickle để tái sử dụng sau này.
    import pickle

    with open(model_path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("Two-stage GBM re-ranking complete.")
    print(f"Predictions: {pred_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Feature importances: {fi_path}")
    print(f"Model: {model_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
