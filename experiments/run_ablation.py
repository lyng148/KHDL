"""Ablation Study — Phân tích ảnh hưởng của từng hyperparameter.

Script này chạy systematic experiments để trả lời:
    1. SVD: n_components ảnh hưởng thế nào? IDF có giúp không?
    2. ALS: n_factors, alpha, regularization tác động ra sao?
    3. ItemCF: similarity mode nào tốt nhất? neighbor_k ảnh hưởng gì?

Output:
    - ablation_results.csv — bảng kết quả tất cả experiments
    - ablation_*.png — biểu đồ cho từng ablation
    - ablation_report.md — báo cáo tổng kết

Chạy: python experiments/run_ablation.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False

# =====================================================================
# Config
# =====================================================================

EVAL_K = 50
PREDICTION_K = 100

# Ablation configurations
# Mỗi key là tên experiment, value là dict chứa:
#   - model: tên model (svd, als, itemcf)
#   - param_name: tên hyperparameter thay đổi
#   - param_values: các giá trị cần thử
#   - fixed_params: các hyperparameters giữ cố định

ABLATION_CONFIGS = {
    # ---- SVD Ablations ----
    "svd_n_components": {
        "model": "svd",
        "param_name": "n_components",
        "param_values": [20, 50, 100, 150, 200, 300],
        "fixed_params": {
            "use_idf": True,
            "normalize_rows": True,
            "random_state": 42,
        },
        "description": "Ảnh hưởng của số chiều latent factors trong SVD",
    },
    "svd_use_idf": {
        "model": "svd",
        "param_name": "use_idf",
        "param_values": [True, False],
        "fixed_params": {
            "n_components": 100,
            "normalize_rows": True,
            "random_state": 42,
        },
        "description": "Tác dụng của IDF weighting trong SVD",
    },
    "svd_normalize_rows": {
        "model": "svd",
        "param_name": "normalize_rows",
        "param_values": [True, False],
        "fixed_params": {
            "n_components": 100,
            "use_idf": True,
            "random_state": 42,
        },
        "description": "Tác dụng của L2 row normalization trong SVD",
    },

    # ---- ALS Ablations ----
    "als_n_factors": {
        "model": "als",
        "param_name": "n_factors",
        "param_values": [16, 32, 64, 128],
        "fixed_params": {
            "alpha": 40.0,
            "regularization": 0.1,
            "n_iters": 15,
            "random_state": 42,
        },
        "description": "Ảnh hưởng của số latent factors trong ALS",
    },
    "als_alpha": {
        "model": "als",
        "param_name": "alpha",
        "param_values": [5, 10, 20, 40, 80],
        "fixed_params": {
            "n_factors": 64,
            "regularization": 0.1,
            "n_iters": 15,
            "random_state": 42,
        },
        "description": "Ảnh hưởng của confidence scaling α trong ALS",
    },
    "als_regularization": {
        "model": "als",
        "param_name": "regularization",
        "param_values": [0.01, 0.05, 0.1, 0.5, 1.0],
        "fixed_params": {
            "n_factors": 64,
            "alpha": 40.0,
            "n_iters": 15,
            "random_state": 42,
        },
        "description": "Ảnh hưởng của L2 regularization λ trong ALS",
    },

    # ---- ItemCF Ablations ----
    "itemcf_similarity": {
        "model": "itemcf",
        "param_name": "similarity",
        "param_values": ["cosine", "adjusted_cosine", "jaccard", "bm25_cosine"],
        "fixed_params": {
            "neighbor_k": 100,
            "shrink": 10.0,
            "use_iuf": False,
            "significance_beta": 0.0,
        },
        "description": "So sánh các hàm similarity trong ItemCF",
    },
    "itemcf_neighbor_k": {
        "model": "itemcf",
        "param_name": "neighbor_k",
        "param_values": [20, 50, 100, 200, 500],
        "fixed_params": {
            "similarity": "cosine",
            "shrink": 10.0,
            "use_iuf": False,
            "significance_beta": 0.0,
        },
        "description": "Ảnh hưởng của số lượng neighbors trong ItemCF",
    },
    "itemcf_use_iuf": {
        "model": "itemcf",
        "param_name": "use_iuf",
        "param_values": [True, False],
        "fixed_params": {
            "neighbor_k": 100,
            "similarity": "cosine",
            "shrink": 10.0,
            "significance_beta": 0.0,
        },
        "description": "Tác dụng của Inverse User Frequency trong ItemCF",
    },
}


# =====================================================================
# Helpers
# =====================================================================

def _make_pred_dict(rec_df: pd.DataFrame) -> Dict[int, List[int]]:
    y_pred: Dict[int, List[int]] = {}
    for row in rec_df.itertuples(index=False):
        y_pred.setdefault(int(row.user_id), []).append(int(row.video_id))
    return y_pred


def _run_single_experiment(
    model_name: str,
    train_matrix: sp.csr_matrix,
    y_true: Dict[int, int],
    eval_users: List[int],
    params: Dict[str, Any],
) -> Dict[str, float]:
    """Chạy 1 experiment: train model → predict → evaluate."""
    if model_name == "svd":
        from models.svd import predict as svd_predict
        from models.svd import train as svd_train

        model = svd_train(interactions=train_matrix, **params)
        rec_df = svd_predict(
            model=model,
            user_ids=eval_users,
            k=PREDICTION_K,
        )

    elif model_name == "als":
        from models.als import predict as als_predict
        from models.als import train as als_train

        model = als_train(interactions=train_matrix, **params)
        rec_df = als_predict(
            model=model,
            interactions=train_matrix,
            user_ids=eval_users,
            k=PREDICTION_K,
        )

    elif model_name == "itemcf":
        from models.itemcf import predict as itemcf_predict
        from models.itemcf import train as itemcf_train

        model = itemcf_train(interactions=train_matrix, **params)
        rec_df = itemcf_predict(
            model=model,
            interactions=train_matrix,
            user_ids=eval_users,
            k=PREDICTION_K,
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    y_pred = _make_pred_dict(rec_df)

    metrics = {
        f"recall@{EVAL_K}": recall_at_k(y_true, y_pred, EVAL_K),
        f"ndcg@{EVAL_K}": ndcg_at_k(y_true, y_pred, EVAL_K),
        f"map@{EVAL_K}": map_at_k(y_true, y_pred, EVAL_K),
        f"coverage@{EVAL_K}": item_coverage_at_k(y_pred, EVAL_K),
    }

    return metrics


# =====================================================================
# Visualization
# =====================================================================

def _plot_ablation(
    results: List[Dict],
    param_name: str,
    experiment_name: str,
    description: str,
    output_dir: Path,
):
    """Vẽ biểu đồ ablation cho 1 hyperparameter."""
    if not PLOT_AVAILABLE:
        return

    df = pd.DataFrame(results)

    # Đảm bảo param_name là string cho categorical x-axis
    df[param_name] = df[param_name].astype(str)

    sns.set_theme(style="whitegrid", font_scale=1.1)
    metrics = [f"recall@{EVAL_K}", f"ndcg@{EVAL_K}", f"map@{EVAL_K}"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, metric in zip(axes, metrics):
        if metric in df.columns:
            bars = ax.bar(df[param_name], df[metric], color=sns.color_palette("Set2"),
                          edgecolor="black", linewidth=0.5)

            # Highlight best value
            best_idx = df[metric].idxmax()
            bars[best_idx].set_edgecolor("red")
            bars[best_idx].set_linewidth(2.5)

            ax.set_title(metric, fontsize=13)
            ax.set_xlabel(param_name)
            ax.set_ylabel("Score")

            # Add value labels
            for bar, val in zip(bars, df[metric]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.001,
                    f"{val:.4f}",
                    ha="center", va="bottom", fontsize=9,
                )

    fig.suptitle(
        f"Ablation: {description}",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / f"ablation_{experiment_name}.png",
        dpi=300, bbox_inches="tight",
    )
    plt.close()
    print(f"  Plot saved: ablation_{experiment_name}.png")


def _generate_ablation_report(
    all_results: Dict[str, List[Dict]],
    output_dir: Path,
):
    """Tạo báo cáo Markdown tổng kết ablation study."""
    report_path = output_dir / "ablation_report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Ablation Study Report\n\n")
        f.write("## Summary\n\n")
        f.write("This report presents systematic ablation experiments analyzing "
                "the impact of each hyperparameter on model performance.\n\n")

        for exp_name, results in all_results.items():
            config = ABLATION_CONFIGS.get(exp_name, {})
            description = config.get("description", exp_name)
            param_name = config.get("param_name", "param")

            f.write(f"### {exp_name}\n\n")
            f.write(f"**Description:** {description}\n\n")

            df = pd.DataFrame(results)
            try:
                f.write(df.to_markdown(index=False) + "\n\n")
            except ImportError:
                f.write(df.to_csv(index=False) + "\n\n")

            # Find best
            best_idx = df[f"recall@{EVAL_K}"].idxmax()
            best_val = df.loc[best_idx, param_name]
            best_score = df.loc[best_idx, f"recall@{EVAL_K}"]
            f.write(f"**Best {param_name}:** `{best_val}` "
                    f"(Recall@{EVAL_K} = {best_score:.4f})\n\n")

            f.write(f"![Ablation chart](ablation_{exp_name}.png)\n\n")
            f.write("---\n\n")

    print(f"  Report saved: {report_path}")


# =====================================================================
# Main
# =====================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Ablation Study.")
    parser.add_argument(
        "--train-matrix", type=Path,
        default=PROJECT_ROOT / "data/processed/train_matrix.npz",
    )
    parser.add_argument(
        "--test-ground-truth", type=Path,
        default=PROJECT_ROOT / "data/processed/test_ground_truth.json",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "outputs/evaluation/ablation",
    )
    parser.add_argument(
        "--experiments", type=str, nargs="*", default=None,
        help="Specific experiments to run. Default: all. "
             f"Options: {list(ABLATION_CONFIGS.keys())}",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Ablation Study")
    print("=" * 60)

    # Load data
    print("\n[1/3] Loading data...")
    train_matrix = sp.load_npz(args.train_matrix).tocsr()

    with open(args.test_ground_truth, "r") as f:
        gt_raw = json.load(f)
    y_true = {int(k): int(v) for k, v in gt_raw.items()}
    eval_users = sorted(y_true.keys())

    print(f"  Matrix: {train_matrix.shape}, GT users: {len(y_true)}")

    # Select experiments
    experiments = args.experiments or list(ABLATION_CONFIGS.keys())
    print(f"\n[2/3] Running {len(experiments)} ablation experiments...")

    all_results: Dict[str, List[Dict]] = {}
    all_rows = []

    for exp_name in experiments:
        if exp_name not in ABLATION_CONFIGS:
            print(f"  Warning: Unknown experiment '{exp_name}', skipping.")
            continue

        config = ABLATION_CONFIGS[exp_name]
        model_name = config["model"]
        param_name = config["param_name"]
        param_values = config["param_values"]
        fixed_params = config["fixed_params"]
        description = config.get("description", "")

        print(f"\n  === {exp_name} ===")
        print(f"  Model: {model_name}, Varying: {param_name} = {param_values}")

        exp_results = []

        for val in param_values:
            params = {**fixed_params, param_name: val}

            t0 = time.time()
            try:
                metrics = _run_single_experiment(
                    model_name, train_matrix, y_true, eval_users, params,
                )
                elapsed = time.time() - t0

                result_row = {
                    "experiment": exp_name,
                    "model": model_name,
                    param_name: val,
                    "elapsed_sec": round(elapsed, 1),
                    **metrics,
                }
                exp_results.append(result_row)
                all_rows.append(result_row)

                print(
                    f"    {param_name}={val!s:15s} | "
                    f"R@{EVAL_K}={metrics[f'recall@{EVAL_K}']:.4f} | "
                    f"NDCG@{EVAL_K}={metrics[f'ndcg@{EVAL_K}']:.4f} | "
                    f"{elapsed:.1f}s"
                )
            except Exception as e:
                print(f"    {param_name}={val} FAILED: {e}")

        all_results[exp_name] = exp_results

        # Plot per experiment
        _plot_ablation(exp_results, param_name, exp_name, description, args.output_dir)

    # Save all results
    print(f"\n[3/3] Saving results...")

    results_df = pd.DataFrame(all_rows)
    csv_path = args.output_dir / "ablation_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"  CSV: {csv_path}")

    json_path = args.output_dir / "ablation_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  JSON: {json_path}")

    # Generate report
    _generate_ablation_report(all_results, args.output_dir)

    print("\n" + "=" * 60)
    print("Ablation Study Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
