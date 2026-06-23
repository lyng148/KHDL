"""Phân tích hiệu quả model theo nhóm user (User Segment Analysis).

Module này chia users thành các nhóm dựa trên mức độ tương tác,
rồi tính metrics riêng cho từng nhóm.

Mục đích:
- Hiểu model nào hoạt động tốt với cold-start users (ít tương tác)?
- Model nào phù hợp với power users (nhiều tương tác)?
- Có sự trade-off nào giữa các nhóm user không?

Đây là phân tích quan trọng trong nghiên cứu recommendation system
vì nó cho thấy model không chỉ "tốt trung bình" mà còn "tốt ở đâu".

Output:
- segment_analysis.json — metrics per segment per model
- segment_analysis_heatmap.png — heatmap so sánh
- segment_analysis_report.md — báo cáo phân tích
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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
# User Segmentation
# =====================================================================

# Định nghĩa các nhóm user theo số lượng tương tác.
# Ngưỡng được chọn dựa trên phân tích EDA phổ biến trong RecSys research.
SEGMENTS = {
    "cold_start": (0, 5),       # Users có 0-5 interactions → cold-start
    "light": (5, 20),           # Users có 5-20 interactions → light users
    "moderate": (20, 50),       # Users có 20-50 interactions → moderate
    "heavy": (50, 200),         # Users có 50-200 interactions → heavy users
    "power": (200, float("inf")),  # Users có >200 interactions → power users
}


def segment_users(
    train_matrix: sp.csr_matrix,
    ground_truth: Dict[int, int],
) -> Dict[str, List[int]]:
    """Phân nhóm users theo số lượng tương tác trong training data.

    Chỉ segment những users có trong ground truth (để có thể đánh giá).

    Tham số
    ----------
    train_matrix : sp.csr_matrix
        Ma trận user-item training.
    ground_truth : dict
        user_index → item_index.

    Trả về
    -------
    dict[str, list[int]]
        Tên segment → danh sách user indices.
    """
    # Đếm số tương tác của mỗi user
    # user_interactions[u] = số items mà user u đã tương tác trong training
    user_interactions = np.diff(train_matrix.tocsr().indptr)

    segments: Dict[str, List[int]] = {name: [] for name in SEGMENTS}

    for user_id in ground_truth:
        if user_id >= len(user_interactions):
            continue

        n_inter = user_interactions[user_id]

        for seg_name, (low, high) in SEGMENTS.items():
            if low <= n_inter < high:
                segments[seg_name].append(user_id)
                break

    return segments


def evaluate_per_segment(
    y_true: Dict[int, int],
    y_pred: Dict[int, List[int]],
    segments: Dict[str, List[int]],
    k_list: List[int] = [10, 20, 50],
) -> Dict[str, Dict[str, float]]:
    """Tính metrics cho từng segment.

    Trả về dict lồng: segment_name → {metric_name: value}
    """
    results = {}

    for seg_name, user_list in segments.items():
        if not user_list:
            results[seg_name] = {"n_users": 0}
            continue

        # Lọc ground truth và predictions cho segment này
        seg_y_true = {u: y_true[u] for u in user_list if u in y_true}
        seg_y_pred = {u: y_pred.get(u, []) for u in user_list}

        if not seg_y_true:
            results[seg_name] = {"n_users": 0}
            continue

        seg_metrics: Dict[str, float] = {"n_users": len(seg_y_true)}

        for k in k_list:
            seg_metrics[f"recall@{k}"] = recall_at_k(seg_y_true, seg_y_pred, k)
            seg_metrics[f"ndcg@{k}"] = ndcg_at_k(seg_y_true, seg_y_pred, k)
            seg_metrics[f"map@{k}"] = map_at_k(seg_y_true, seg_y_pred, k)

        results[seg_name] = seg_metrics

    return results


def _load_predictions(pred_path: Path) -> Dict[int, List[int]]:
    """Load predictions file và chuyển thành dict."""
    if str(pred_path).endswith(".parquet"):
        df = pd.read_parquet(pred_path)
    else:
        df = pd.read_csv(pred_path)

    y_pred: Dict[int, List[int]] = {}
    for row in df.itertuples(index=False):
        y_pred.setdefault(int(row.user_id), []).append(int(row.video_id))
    return y_pred


# =====================================================================
# Visualization
# =====================================================================


def plot_segment_heatmap(
    all_results: Dict[str, Dict[str, Dict[str, float]]],
    metric: str = "recall@50",
    output_path: Path = None,
):
    """Vẽ heatmap: rows = segments, columns = models.

    Giúp nhìn nhanh model nào tốt ở segment nào.
    """
    if not PLOT_AVAILABLE:
        print("Warning: matplotlib/seaborn not available. Skipping heatmap.")
        return

    models = sorted(all_results.keys())
    seg_names = list(SEGMENTS.keys())

    # Build matrix
    data = []
    for seg in seg_names:
        row = []
        for model in models:
            val = all_results.get(model, {}).get(seg, {}).get(metric, 0.0)
            row.append(val)
        data.append(row)

    df = pd.DataFrame(data, index=seg_names, columns=models)

    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, ax = plt.subplots(figsize=(max(10, len(models) * 2), 6))

    sns.heatmap(
        df,
        annot=True,
        fmt=".4f",
        cmap="YlOrRd",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": metric},
    )

    ax.set_title(f"Model Performance by User Segment ({metric})", pad=15, fontsize=14)
    ax.set_ylabel("User Segment (by # interactions)")
    ax.set_xlabel("Model")

    # Thêm thông tin số users
    for i, seg in enumerate(seg_names):
        for model in models:
            n_users = all_results.get(model, {}).get(seg, {}).get("n_users", 0)
            if n_users > 0 and i == 0:
                break

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300)
        print(f"  Heatmap saved: {output_path}")
    plt.close()


def plot_segment_bar_comparison(
    all_results: Dict[str, Dict[str, Dict[str, float]]],
    metric: str = "recall@50",
    output_path: Path = None,
):
    """Vẽ grouped bar chart: so sánh models theo từng segment."""
    if not PLOT_AVAILABLE:
        return

    models = sorted(all_results.keys())
    seg_names = [s for s in SEGMENTS.keys()
                 if any(all_results.get(m, {}).get(s, {}).get("n_users", 0) > 0
                        for m in models)]

    # Prepare data for seaborn
    rows = []
    for model in models:
        for seg in seg_names:
            val = all_results.get(model, {}).get(seg, {}).get(metric, 0.0)
            n_users = all_results.get(model, {}).get(seg, {}).get("n_users", 0)
            low, high = SEGMENTS[seg]
            label = f"{seg}\n({low}-{int(high) if high != float('inf') else '∞'})\nn={n_users}"
            rows.append({"Model": model, "Segment": label, metric: val})

    df = pd.DataFrame(rows)

    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(max(12, len(seg_names) * 3), 6))

    sns.barplot(data=df, x="Segment", y=metric, hue="Model", palette="Set2", ax=ax)

    ax.set_title(f"Cold-Start Analysis: {metric} by User Segment", pad=15, fontsize=14)
    ax.set_ylabel(metric)
    ax.set_xlabel("User Segment (by training interactions)")
    ax.legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"  Bar chart saved: {output_path}")
    plt.close()


def generate_segment_report(
    all_results: Dict[str, Dict[str, Dict[str, float]]],
    segments_info: Dict[str, List[int]],
    output_path: Path,
):
    """Tạo báo cáo Markdown phân tích segment."""
    models = sorted(all_results.keys())
    metric_key = "recall@50"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# User Segment Analysis Report\n\n")

        f.write("## 1. Segment Definitions\n\n")
        f.write("| Segment | Interactions Range | # Users |\n")
        f.write("|---------|-------------------|----------|\n")
        for seg_name, (low, high) in SEGMENTS.items():
            n = len(segments_info.get(seg_name, []))
            high_str = str(int(high)) if high != float("inf") else "∞"
            f.write(f"| {seg_name} | [{low}, {high_str}) | {n} |\n")

        f.write("\n## 2. Performance Comparison (Recall@50)\n\n")

        # Table header
        header = "| Segment |"
        sep = "|---------|"
        for model in models:
            header += f" {model} |"
            sep += "--------|"
        f.write(header + "\n" + sep + "\n")

        # Table rows
        for seg_name in SEGMENTS:
            row = f"| {seg_name} |"
            values = []
            for model in models:
                val = all_results.get(model, {}).get(seg_name, {}).get(metric_key, 0.0)
                values.append(val)
                row += f" {val:.4f} |"
            f.write(row + "\n")

        f.write("\n## 3. Key Findings\n\n")

        # Tìm model tốt nhất cho cold-start
        cold_start_best = None
        cold_start_best_val = -1
        for model in models:
            val = all_results.get(model, {}).get("cold_start", {}).get(metric_key, 0.0)
            if val > cold_start_best_val:
                cold_start_best_val = val
                cold_start_best = model

        heavy_best = None
        heavy_best_val = -1
        for model in models:
            val = all_results.get(model, {}).get("heavy", {}).get(metric_key, 0.0)
            if val > heavy_best_val:
                heavy_best_val = val
                heavy_best = model

        if cold_start_best:
            f.write(f"- **Best for cold-start users:** `{cold_start_best}` "
                    f"(Recall@50 = {cold_start_best_val:.4f})\n")
        if heavy_best:
            f.write(f"- **Best for heavy users:** `{heavy_best}` "
                    f"(Recall@50 = {heavy_best_val:.4f})\n")

        f.write("\n## 4. Visualization\n\n")
        f.write("See the following files in this directory:\n")
        f.write("- `segment_heatmap.png` — Heatmap of model × segment performance\n")
        f.write("- `segment_bar_comparison.png` — Grouped bar chart comparison\n")

    print(f"  Report saved: {output_path}")


# =====================================================================
# Main
# =====================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="User Segment Analysis for Recommendation Models.",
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
        "--preds-dir", type=Path,
        default=PROJECT_ROOT / "outputs/model_predictions",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "outputs/evaluation/segment_analysis",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("User Segment Analysis")
    print("=" * 60)

    # 1. Load data
    print("\n[1/4] Loading data...")
    train_matrix = sp.load_npz(args.train_matrix).tocsr()

    with open(args.test_ground_truth, "r") as f:
        gt_raw = json.load(f)
    y_true = {int(k): int(v) for k, v in gt_raw.items()}

    print(f"  Users: {train_matrix.shape[0]}, Items: {train_matrix.shape[1]}")
    print(f"  Ground truth users: {len(y_true)}")

    # 2. Segment users
    print("\n[2/4] Segmenting users...")
    segments = segment_users(train_matrix, y_true)

    user_interactions = np.diff(train_matrix.indptr)
    for seg_name, user_list in segments.items():
        if user_list:
            inter_counts = user_interactions[user_list]
            print(f"  {seg_name:12s}: {len(user_list):6d} users "
                  f"(avg interactions: {np.mean(inter_counts):.1f}, "
                  f"median: {np.median(inter_counts):.0f})")
        else:
            print(f"  {seg_name:12s}: {0:6d} users")

    # 3. Evaluate each model per segment
    print("\n[3/4] Evaluating models per segment...")
    pred_files = list(args.preds_dir.glob("*_recommendations.*"))

    if not pred_files:
        print(f"  No prediction files found in {args.preds_dir}")
        return

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for pred_file in sorted(pred_files):
        model_name = pred_file.name
        for suffix in ["_recommendations.parquet", "_recommendations.csv",
                        "_recommendations.cf", ".parquet", ".csv"]:
            model_name = model_name.replace(suffix, "")

        print(f"\n  Evaluating: {model_name}")
        y_pred = _load_predictions(pred_file)

        seg_results = evaluate_per_segment(
            y_true, y_pred, segments, k_list=[10, 20, 50],
        )

        all_results[model_name] = seg_results

        for seg_name, metrics in seg_results.items():
            n = metrics.get("n_users", 0)
            r50 = metrics.get("recall@50", 0.0)
            print(f"    {seg_name:12s}: n={n:5d}, Recall@50={r50:.4f}")

    # 4. Save results and visualizations
    print("\n[4/4] Saving results and visualizations...")

    # Save raw results
    results_path = args.output_dir / "segment_analysis.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  Results saved: {results_path}")

    # Plots
    plot_segment_heatmap(
        all_results,
        metric="recall@50",
        output_path=args.output_dir / "segment_heatmap.png",
    )

    plot_segment_bar_comparison(
        all_results,
        metric="recall@50",
        output_path=args.output_dir / "segment_bar_comparison.png",
    )

    # Report
    generate_segment_report(
        all_results, segments,
        output_path=args.output_dir / "segment_analysis_report.md",
    )

    print("\n" + "=" * 60)
    print("Segment analysis complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
