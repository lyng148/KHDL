"""Script chạy mô hình NCF (Neural Collaborative Filtering) trên KuaiRand.

Mô hình deep learning đầu tiên trong pipeline:
    - NeuMF = GMF + MLP (He et al., 2017)
    - Negative sampling với tỷ lệ cấu hình được
    - Early stopping dựa trên Recall@K validation
    - Lưu training history để vẽ learning curve

Tất cả siêu tham số nằm ở đầu file để dễ tinh chỉnh.
"""

from __future__ import annotations

import argparse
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

from evaluation.metrics import (
    hit_rate_at_k,
    item_coverage_at_k,
    map_at_k,
    ndcg_at_k,
    recall_at_k,
)
from models.ncf import predict, train

# -----------------------------------------------------------------------------
# Siêu tham số — Chỉnh sửa ở đây
# -----------------------------------------------------------------------------

# Kiến trúc NeuMF
GMF_DIM = 32                    # Embedding dimension cho GMF branch
MLP_DIM = 32                    # Embedding dimension cho MLP branch
MLP_LAYERS = [128, 64, 32]     # Kiến trúc hidden layers của MLP
DROPOUT = 0.2                   # Dropout rate

# Training
NEG_RATIO = 8                   # Số negative samples / positive sample
BATCH_SIZE = 8192               # Batch size
LEARNING_RATE = 1e-3            # Learning rate
WEIGHT_DECAY = 1e-5             # L2 regularization
N_EPOCHS = 15                # Số epoch tối đa
EARLY_STOP_PATIENCE = 3         # Dừng sớm sau N epoch không cải thiện

# Evaluation
EVAL_K_LIST = [10, 20, 50, 100]  # Các mốc K để đánh giá
PREDICTION_TOP_K = 100           # Số items gợi ý tối đa lưu ra file

RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate NCF (NeuMF) model on KuaiRand.",
    )
    parser.add_argument(
        "--train-matrix", type=Path,
        default=PROJECT_ROOT / "data/processed/train_matrix.npz",
    )
    parser.add_argument(
        "--test-ground-truth", type=Path,
        default=PROJECT_ROOT / "data/processed/test_ground_truth.json",
    )
    parser.add_argument(
        "--pred-dir", type=Path,
        default=PROJECT_ROOT / "outputs/model_predictions",
    )
    parser.add_argument(
        "--eval-dir", type=Path,
        default=PROJECT_ROOT / "outputs/evaluation/ncf",
    )
    parser.add_argument(
        "--model-dir", type=Path,
        default=PROJECT_ROOT / "outputs/models",
    )
    return parser.parse_args()


def _make_pred_dict(rec_df: pd.DataFrame) -> dict[int, list[int]]:
    """Chuyển DataFrame gợi ý thành dict user_id -> list[video_id]."""
    y_pred: dict[int, list[int]] = {}
    for row in rec_df.itertuples(index=False):
        y_pred.setdefault(int(row.user_id), []).append(int(row.video_id))
    return y_pred


def _evaluate_multi_k(
    y_true: dict[int, int],
    y_pred: dict[int, list[int]],
    eval_k_list: list[int],
) -> dict[str, float]:
    """Tính nhiều metrics tại nhiều mốc K."""
    out: dict[str, float] = {}
    for k in eval_k_list:
        out[f"recall@{k}"] = recall_at_k(y_true, y_pred, k)
        out[f"hit_rate@{k}"] = hit_rate_at_k(y_true, y_pred, k)
        out[f"ndcg@{k}"] = ndcg_at_k(y_true, y_pred, k)
        out[f"map@{k}"] = map_at_k(y_true, y_pred, k)
        out[f"coverage@{k}"] = item_coverage_at_k(y_pred, k)
    return out


def _save_learning_curve(history: dict, eval_dir: Path):
    """Vẽ learning curve nếu matplotlib có sẵn."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set_theme(style="whitegrid", font_scale=1.1)
    except ImportError:
        print("Warning: matplotlib/seaborn not available. Skipping learning curve plot.")
        return

    epochs = history.get("epoch", [])
    train_loss = history.get("train_loss", [])
    val_recall = history.get("val_recall", [])

    if not epochs:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot training loss
    ax1.plot(epochs, train_loss, "b-o", linewidth=2, markersize=5, label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.set_title("NCF Training Loss", pad=10)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot validation recall
    if any(v > 0 for v in val_recall):
        ax2.plot(epochs, val_recall, "r-o", linewidth=2, markersize=5, label="Val Recall@50")
        best_epoch = epochs[np.argmax(val_recall)]
        best_val = max(val_recall)
        ax2.axvline(x=best_epoch, color="green", linestyle="--", alpha=0.5,
                     label=f"Best epoch: {best_epoch}")
        ax2.annotate(
            f"{best_val:.4f}",
            xy=(best_epoch, best_val),
            xytext=(best_epoch + 1, best_val - 0.01),
            arrowprops=dict(arrowstyle="->", color="green"),
            fontsize=10, color="green",
        )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Recall@50")
    ax2.set_title("NCF Validation Recall", pad=10)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(eval_dir / "ncf_learning_curve.png", dpi=300)
    plt.close()
    print(f"Learning curve saved: {eval_dir / 'ncf_learning_curve.png'}")


def main():
    args = parse_args()
    args.pred_dir.mkdir(parents=True, exist_ok=True)
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("NCF (Neural Collaborative Filtering) — NeuMF")
    print("=" * 60)

    # 1. Load data
    print("\n[1/5] Loading data...")
    train_matrix = sp.load_npz(args.train_matrix).tocsr()
    n_users, n_items = train_matrix.shape
    n_interactions = train_matrix.nnz
    print(f"  Users: {n_users}, Items: {n_items}, Interactions: {n_interactions}")
    print(f"  Sparsity: {1 - n_interactions / (n_users * n_items):.6f}")

    # Load ground truth cho validation và evaluation
    with open(args.test_ground_truth, "r") as f:
        gt_raw = json.load(f)
    y_true = {int(k): int(v) for k, v in gt_raw.items()}
    print(f"  Ground truth users: {len(y_true)}")

    # 2. Train NCF model
    print(f"\n[2/5] Training NCF...")
    print(f"  Architecture: GMF({GMF_DIM}) + MLP({MLP_DIM}, layers={MLP_LAYERS})")
    print(f"  Neg ratio: {NEG_RATIO}, Batch: {BATCH_SIZE}, LR: {LEARNING_RATE}")

    t0 = time.time()
    ncf_model = train(
        interactions=train_matrix,
        gmf_dim=GMF_DIM,
        mlp_dim=MLP_DIM,
        mlp_layers=MLP_LAYERS,
        dropout=DROPOUT,
        neg_ratio=NEG_RATIO,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        n_epochs=N_EPOCHS,
        early_stop_patience=EARLY_STOP_PATIENCE,
        ground_truth=None,
        eval_k=50,
        random_state=RANDOM_STATE,
        verbose=True,
    )
    train_time = time.time() - t0
    print(f"\n  Training time: {train_time:.1f}s")

    # 3. Save learning curve
    print("\n[3/5] Saving learning curve...")
    _save_learning_curve(ncf_model.training_history, args.eval_dir)

    # Save training history as JSON
    history_path = args.eval_dir / "ncf_training_history.json"
    with open(history_path, "w") as f:
        json.dump(ncf_model.training_history, f, indent=2)
    print(f"  Training history: {history_path}")

    # 4. Generate predictions
    print(f"\n[4/5] Generating predictions (top-{PREDICTION_TOP_K})...")
    eval_users = sorted(y_true.keys())

    t0 = time.time()
    rec_df = predict(
        ncf_model=ncf_model,
        user_ids=eval_users,
        k=PREDICTION_TOP_K,
    )
    predict_time = time.time() - t0
    print(f"  Predictions generated: {len(rec_df)} rows in {predict_time:.1f}s")

    # Save predictions
    pred_path = args.pred_dir / "ncf_recommendations.parquet"
    rec_df.to_parquet(pred_path, index=False)
    print(f"  Predictions saved: {pred_path}")

    # 5. Evaluate
    print(f"\n[5/5] Evaluating at K={EVAL_K_LIST}...")
    y_pred = _make_pred_dict(rec_df)
    metrics = _evaluate_multi_k(y_true, y_pred, EVAL_K_LIST)

    # Add metadata
    result = {
        "model": "ncf",
        "architecture": {
            "gmf_dim": GMF_DIM,
            "mlp_dim": MLP_DIM,
            "mlp_layers": MLP_LAYERS,
            "dropout": DROPOUT,
        },
        "training": {
            "neg_ratio": NEG_RATIO,
            "batch_size": BATCH_SIZE,
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "n_epochs": N_EPOCHS,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "train_time_sec": round(train_time, 1),
            "predict_time_sec": round(predict_time, 1),
        },
        "num_eval_users": len(eval_users),
        **metrics,
    }

    metrics_path = args.eval_dir / "ncf_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2)

    # Save model
    model_path = args.model_dir / "ncf_best_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(ncf_model, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Print results
    print("\n" + "=" * 60)
    print("NCF Results")
    print("=" * 60)
    for k in EVAL_K_LIST:
        print(
            f"  K={k:3d} | "
            f"Recall: {metrics[f'recall@{k}']:.4f} | "
            f"NDCG: {metrics[f'ndcg@{k}']:.4f} | "
            f"MAP: {metrics[f'map@{k}']:.4f} | "
            f"Coverage: {metrics[f'coverage@{k}']}"
        )
    print(f"\n  Predictions: {pred_path}")
    print(f"  Metrics: {metrics_path}")
    print(f"  Model: {model_path}")
    print(f"  Learning curve: {args.eval_dir / 'ncf_learning_curve.png'}")


if __name__ == "__main__":
    main()
