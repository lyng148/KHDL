"""Script chạy mô hình ItemCF baseline trên các artifact KuaiRand đã xử lý.

Tất cả các siêu tham số đều nằm ở trên cùng để dễ dàng tinh chỉnh.
"""

# File này dùng để chạy model ItemCF từ đầu đến cuối.
# Nói dễ hiểu, script sẽ:
# 1. Đọc ma trận train đã được tạo ở bước preprocessing.
# 2. Train ItemCF để học xem video/item nào giống video/item nào.
# 3. Dùng model để gợi ý video cho user.
# 4. Lưu kết quả gợi ý ra file parquet.
# 5. Lưu model đã train ra file pkl để dùng lại.
# 6. Nếu bật evaluation/grid search thì chấm điểm và tìm tham số tốt.

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import hit_rate_at_k, map_at_k, ndcg_at_k, recall_at_k
from models.itemcf import predict, train

# -----------------------------------------------------------------------------
# Siêu tham số có thể tinh chỉnh
# -----------------------------------------------------------------------------
# Các biến bên dưới là tham số có thể chỉnh để thử nghiệm.
# "GRID" nghĩa là có nhiều giá trị để thử khi bật RUN_GRID_SEARCH=True.
# Nếu không bật grid search, code thường lấy giá trị đầu tiên trong list.

# neighbor_k = mỗi item giữ lại bao nhiêu item giống nó nhất.
# Ví dụ 100 nghĩa là mỗi video chỉ nhớ 100 video gần giống nhất.
GRID_NEIGHBOR_K = [100, 200, 400, 800]

# shrink = mức làm giảm similarity khi bằng chứng còn ít.
# shrink càng lớn thì điểm similarity càng "thận trọng".
GRID_SHRINK = [0.0, 10.0, 20.0, 50.0]

# Các mốc k dùng để đánh giá: recall@10, recall@20, ...
GRID_EVAL_K = [10, 20, 100, 200]

# Khi xuất kết quả cuối cùng, mỗi user lấy tối đa 200 recommendation.
PREDICTION_TOP_K = 200

# Các cách tính item-item similarity sẽ thử.
GRID_SIMILARITY = ["cosine", "jaccard", "bm25_cosine"]

# significance_beta = mức phạt cho cặp item có ít user cùng xem.
# 0.0 nghĩa là tắt phạt.
FIXED_SIGNIFICANCE_BETA = 0.0

# use_iuf=True sẽ giảm ảnh hưởng của item/video quá phổ biến.
FIXED_USE_IUF = False

# Tham số riêng cho BM25 similarity.
BM25_K1 = 1.2
BM25_B = 0.75

# Phạt item quá phổ biến khi predict.
# 0.5 nghĩa là vẫn cho item phổ biến xuất hiện, nhưng giảm bớt điểm của chúng.
POPULARITY_PENALTY_GAMMA = 0.5

# Các công tắc điều khiển script.
USE_TIME_DECAY = False

# True: thử nhiều bộ tham số trong GRID_* rồi chọn bộ tốt nhất.
# False: chỉ chạy 1 cấu hình.
RUN_GRID_SEARCH = False
# Giữ đánh giá nội bộ ở chế độ tắt mặc định để tránh xung đột với bộ đánh giá của nhóm.
# True: tự chấm điểm bằng test_ground_truth.
# False: chỉ train và xuất prediction/model, không tự chấm điểm.
RUN_EVALUATION = False


def parse_args() -> argparse.Namespace:
    # Hàm này đọc tham số từ command line.
    # Nếu không truyền gì, nó dùng các đường dẫn mặc định trong project.
    parser = argparse.ArgumentParser(description="Run ItemCF hyper-parameter search.")
    parser.add_argument("--train-matrix", type=Path, default=PROJECT_ROOT / "data/processed/train_matrix.npz")
    parser.add_argument("--test-ground-truth", type=Path, default=PROJECT_ROOT / "data/processed/test_ground_truth.json")
    parser.add_argument("--pred-dir", type=Path, default=PROJECT_ROOT / "outputs/model_predictions")
    parser.add_argument("--eval-dir", type=Path, default=PROJECT_ROOT / "outputs/evaluation/itemcf")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "outputs/models")
    return parser.parse_args()


def _make_pred_dict(rec_df: pd.DataFrame) -> dict[int, list[int]]:
    # Chuyển DataFrame recommendation thành dictionary để hàm metric dễ dùng.
    #
    # Từ dạng bảng:
    # user_id | video_id | score | rank
    #
    # Sang dạng:
    # {
    #   user_1: [video_a, video_b, video_c],
    #   user_2: [video_d, video_e],
    # }
    y_pred: dict[int, list[int]] = {}
    for row in rec_df.itertuples(index=False):
        y_pred.setdefault(int(row.user_id), []).append(int(row.video_id))
    return y_pred


def _evaluate_multi_k(
    y_true: dict[int, int],
    y_pred: dict[int, list[int]],
    eval_k_list: list[int],
) -> dict[str, float]:
    # Tính nhiều metric tại nhiều mốc k.
    # Ví dụ với k=10 sẽ có recall@10, hit_rate@10, ndcg@10, map@10.
    out: dict[str, float] = {}
    for k in eval_k_list:
        out[f"recall@{k}"] = recall_at_k(y_true, y_pred, k)
        out[f"hit_rate@{k}"] = hit_rate_at_k(y_true, y_pred, k)
        out[f"ndcg@{k}"] = ndcg_at_k(y_true, y_pred, k)
        out[f"map@{k}"] = map_at_k(y_true, y_pred, k)
    return out


def _clip_topk_for_export(rec_df: pd.DataFrame, k: int) -> pd.DataFrame:
    # Khi model predict nhiều hơn số cần nộp/xuất,
    # hàm này cắt lại chỉ còn top-k recommendation cho mỗi user.
    if "rank" in rec_df.columns:
        # Nếu đã có cột rank thì lấy những dòng rank <= k.
        out = rec_df[rec_df["rank"] <= k].copy()
    else:
        # Nếu chưa có rank, tự sắp xếp theo score rồi lấy k dòng đầu mỗi user.
        out = (
            rec_df.sort_values(["user_id", "score"], ascending=[True, False])
            .groupby("user_id", as_index=False)
            .head(k)
            .copy()
        )
    return out.sort_values(["user_id", "rank"], ascending=[True, True], kind="stable")


def main():
    # Điểm bắt đầu chính của script.
    args = parse_args()

    # Tạo các thư mục output nếu chưa tồn tại.
    args.pred_dir.mkdir(parents=True, exist_ok=True)
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    # Load ma trận train đã được lưu từ preprocessing.
    # Đây là ma trận user-item: user nào đã tương tác với item nào.
    train_matrix = sp.load_npz(args.train_matrix).tocsr()

    # Các đường dẫn file output.
    grid_path = args.eval_dir / "itemcf_grid_results.csv"
    best_metrics_path = args.eval_dir / "itemcf_best_metrics.json"
    best_rec_path = args.pred_dir / "itemcf_recommendations.parquet"
    best_model_path = args.model_dir / "itemcf_best_model.pkl"

    # Nhánh 1: dùng lại cấu hình tốt nhất đã lưu từ lần trước.
    # Nếu không bật grid search và file best_metrics đã tồn tại,
    # script sẽ không tìm tham số lại, mà train theo cấu hình đã biết.
    if (not RUN_GRID_SEARCH) and best_metrics_path.exists():
        with open(best_metrics_path, "r") as f:
            best_cfg = json.load(f)

        # Train lại model bằng bộ tham số tốt nhất đã lưu.
        model = train(
            interactions=train_matrix,
            neighbor_k=int(best_cfg["neighbor_k"]),
            shrink=float(best_cfg["shrink"]),
            similarity=str(best_cfg["similarity"]),
            use_iuf=bool(best_cfg.get("use_iuf", FIXED_USE_IUF)),
            significance_beta=float(best_cfg.get("significance_beta", FIXED_SIGNIFICANCE_BETA)),
            bm25_k1=float(best_cfg.get("bm25_k1", BM25_K1)),
            bm25_b=float(best_cfg.get("bm25_b", BM25_B)),
        )

        # Predict recommendation cho tất cả user trong train_matrix.
        rec_df = predict(
            model=model,
            interactions=train_matrix,
            user_ids=np.arange(train_matrix.shape[0], dtype=np.int64),
            k=max(PREDICTION_TOP_K, max(GRID_EVAL_K)),
            popularity_penalty_gamma=POPULARITY_PENALTY_GAMMA,
        )

        # Lưu top recommendation ra file parquet.
        _clip_topk_for_export(rec_df, PREDICTION_TOP_K).to_parquet(best_rec_path, index=False)

        # Lưu model ra file pkl để lần sau có thể load lại.
        with open(best_model_path, "wb") as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Nếu bật RUN_EVALUATION, chấm điểm lại cấu hình này.
        if RUN_EVALUATION:
            with open(args.test_ground_truth, "r") as f:
                gt_raw = json.load(f)
            # Ground truth dạng: user_id -> video đúng cần dự đoán.
            y_true = {int(k): int(v) for k, v in gt_raw.items()}
            eval_users = sorted(y_true.keys())

            # Chỉ predict cho các user có ground truth để đánh giá.
            eval_rec_df = predict(
                model=model,
                interactions=train_matrix,
                user_ids=eval_users,
                k=max(GRID_EVAL_K),
                popularity_penalty_gamma=POPULARITY_PENALTY_GAMMA,
            )
            y_pred = _make_pred_dict(eval_rec_df)
            metrics = _evaluate_multi_k(y_true, y_pred, GRID_EVAL_K)

            # Gom tham số + metric vào một dict để lưu json.
            row = {
                "neighbor_k": int(best_cfg["neighbor_k"]),
                "shrink": float(best_cfg["shrink"]),
                "similarity": str(best_cfg["similarity"]),
                "significance_beta": float(best_cfg.get("significance_beta", FIXED_SIGNIFICANCE_BETA)),
                "use_iuf": bool(best_cfg.get("use_iuf", FIXED_USE_IUF)),
                "bm25_k1": float(best_cfg.get("bm25_k1", BM25_K1)),
                "bm25_b": float(best_cfg.get("bm25_b", BM25_B)),
                "popularity_penalty_gamma": POPULARITY_PENALTY_GAMMA,
                "num_eval_users": len(eval_users),
                **metrics,
            }
            with open(best_metrics_path, "w") as f:
                json.dump(row, f, indent=2)

        print("Best metrics found; skipped grid search and evaluation.")
        print(f"Predictions: {best_rec_path}")
        if RUN_EVALUATION:
            print(f"Metrics: {best_metrics_path}")
        print(f"Model: {best_model_path}")
        return

    # Chuẩn bị dữ liệu đánh giá.
    # Nếu không bật evaluation/grid search thì 2 biến này để rỗng.
    y_true: dict[int, int] = {}
    eval_users: list[int] = []
    max_eval_k = max(GRID_EVAL_K)

    # Khi cần đánh giá, load file ground truth.
    if RUN_EVALUATION or RUN_GRID_SEARCH:
        with open(args.test_ground_truth, "r") as f:
            gt_raw = json.load(f)
        y_true = {int(k): int(v) for k, v in gt_raw.items()}
        eval_users = sorted(y_true.keys())

    # Nhánh 2: grid search.
    # Tức là thử nhiều cấu hình tham số rồi chọn cấu hình có metric tốt nhất.
    if RUN_GRID_SEARCH:
        # Grid search cần metric để biết cấu hình nào tốt,
        # nên bắt buộc phải bật RUN_EVALUATION=True.
        if not RUN_EVALUATION:
            raise ValueError("RUN_GRID_SEARCH=True requires RUN_EVALUATION=True.")

        # Nơi lưu kết quả của từng cấu hình.
        grid_records = []
        # Lưu cấu hình tốt nhất theo recall@100, rồi phụ bằng ndcg@100/map@100.
        best_by_recall100 = None
        best_rec_df = None
        best_model = None

        # Tạo tất cả tổ hợp tham số cần thử.
        # Ví dụ neighbor_k có 4 giá trị, shrink có 4, similarity có 3 -> 4*4*3 = 48 cấu hình.
        all_combos = list(itertools.product(GRID_NEIGHBOR_K, GRID_SHRINK, GRID_SIMILARITY))
        print(f"Grid size: {len(all_combos)} combinations")

        for idx, (neighbor_k, shrink, similarity) in enumerate(all_combos, start=1):
            t0 = time.time()

            # Train model với một bộ tham số cụ thể.
            model = train(
                interactions=train_matrix,
                neighbor_k=neighbor_k,
                shrink=shrink,
                similarity=similarity,
                use_iuf=FIXED_USE_IUF,
                significance_beta=FIXED_SIGNIFICANCE_BETA,
                bm25_k1=BM25_K1,
                bm25_b=BM25_B,
            )

            # Predict trên tập user dùng để đánh giá.
            rec_df = predict(
                model=model,
                interactions=train_matrix,
                user_ids=eval_users,
                k=max_eval_k,
                popularity_penalty_gamma=POPULARITY_PENALTY_GAMMA,
            )

            # Chuyển prediction sang dạng dict rồi tính metric.
            y_pred = _make_pred_dict(rec_df)
            metrics = _evaluate_multi_k(y_true, y_pred, GRID_EVAL_K)

            # Lưu lại đầy đủ tham số và kết quả của cấu hình hiện tại.
            row = {
                "neighbor_k": neighbor_k,
                "shrink": shrink,
                "similarity": similarity,
                "significance_beta": FIXED_SIGNIFICANCE_BETA,
                "use_iuf": FIXED_USE_IUF,
                "bm25_k1": BM25_K1,
                "bm25_b": BM25_B,
                "popularity_penalty_gamma": POPULARITY_PENALTY_GAMMA,
                "num_eval_users": len(eval_users),
                "elapsed_sec": time.time() - t0,
                **metrics,
            }
            grid_records.append(row)

            # Chọn cấu hình tốt nhất.
            # Ưu tiên recall@100, nếu bằng nhau thì xét ndcg@100, rồi map@100.
            key = (row["recall@100"], row["ndcg@100"], row["map@100"])
            if best_by_recall100 is None or key > (
                best_by_recall100["recall@100"],
                best_by_recall100["ndcg@100"],
                best_by_recall100["map@100"],
            ):
                best_by_recall100 = row
                best_rec_df = rec_df.copy()
                best_model = model

            # In tiến độ để biết script đang chạy đến cấu hình nào.
            print(
                f"[{idx}/{len(all_combos)}] sim={similarity}, nk={neighbor_k}, "
                f"sh={shrink}, sig={FIXED_SIGNIFICANCE_BETA}, iuf={FIXED_USE_IUF} | "
                f"R@10={row['recall@10']:.4f}, R@20={row['recall@20']:.4f}, "
                f"R@100={row['recall@100']:.4f}, R@200={row['recall@200']:.4f}"
            )

        # Sau khi thử hết grid, lưu bảng kết quả và cấu hình tốt nhất.
        grid_df = pd.DataFrame(grid_records).sort_values(["recall@100", "ndcg@100", "map@100"], ascending=False)
        grid_df.to_csv(grid_path, index=False)
        with open(best_metrics_path, "w") as f:
            json.dump(best_by_recall100, f, indent=2)
        if best_rec_df is not None:
            _clip_topk_for_export(best_rec_df, PREDICTION_TOP_K).to_parquet(best_rec_path, index=False)
        if best_model is not None:
            with open(best_model_path, "wb") as f:
                pickle.dump(best_model, f, protocol=pickle.HIGHEST_PROTOCOL)

        print("ItemCF grid search complete.")
        print(f"Grid results: {grid_path}")
        print(f"Best metrics: {best_metrics_path}")
        print(f"Best recommendations: {best_rec_path}")
        print(f"Best model: {best_model_path}")
        print(json.dumps(best_by_recall100, indent=2))
        return

    # Nhánh 3: chạy một cấu hình duy nhất.
    # Nhánh này xảy ra khi:
    # - không bật grid search
    # - chưa có file best_metrics_path để dùng lại cấu hình cũ
    #
    # Code lấy giá trị đầu tiên trong các list GRID_*.
    model = train(
        interactions=train_matrix,
        neighbor_k=GRID_NEIGHBOR_K[0],
        shrink=GRID_SHRINK[0],
        similarity=GRID_SIMILARITY[0],
        use_iuf=FIXED_USE_IUF,
        significance_beta=FIXED_SIGNIFICANCE_BETA,
        bm25_k1=BM25_K1,
        bm25_b=BM25_B,
    )

    # Predict cho tất cả user rồi lưu top recommendation.
    rec_df = predict(
        model=model,
        interactions=train_matrix,
        user_ids=np.arange(train_matrix.shape[0], dtype=np.int64),
        k=max(PREDICTION_TOP_K, max_eval_k),
        popularity_penalty_gamma=POPULARITY_PENALTY_GAMMA,
    )
    _clip_topk_for_export(rec_df, PREDICTION_TOP_K).to_parquet(best_rec_path, index=False)

    # Lưu model đã train.
    with open(best_model_path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Nếu bật evaluation thì chấm điểm luôn cấu hình vừa chạy.
    if RUN_EVALUATION:
        eval_rec_df = predict(
            model=model,
            interactions=train_matrix,
            user_ids=eval_users,
            k=max_eval_k,
            popularity_penalty_gamma=POPULARITY_PENALTY_GAMMA,
        )
        y_pred = _make_pred_dict(eval_rec_df)
        metrics = _evaluate_multi_k(y_true, y_pred, GRID_EVAL_K)

        # Lưu metric và tham số của cấu hình single-run.
        row = {
            "neighbor_k": GRID_NEIGHBOR_K[0],
            "shrink": GRID_SHRINK[0],
            "similarity": GRID_SIMILARITY[0],
            "significance_beta": FIXED_SIGNIFICANCE_BETA,
            "use_iuf": FIXED_USE_IUF,
            "bm25_k1": BM25_K1,
            "bm25_b": BM25_B,
            "popularity_penalty_gamma": POPULARITY_PENALTY_GAMMA,
            "num_eval_users": len(eval_users),
            **metrics,
        }
        with open(best_metrics_path, "w") as f:
            json.dump(row, f, indent=2)
        print("Single-config run complete with evaluation.")
        print(f"Best metrics: {best_metrics_path}")
    else:
        print("Single-config run complete without evaluation.")

    print(f"Predictions: {best_rec_path}")
    print(f"Model: {best_model_path}")


if __name__ == "__main__":
    main()
