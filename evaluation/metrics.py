"""Các chỉ số xếphang độc lập với mô hình (Model-agnostic ranking metrics).

Hợp đồng I/O (tối giản):
- Đầu vào cho mỗi chỉ số:
  - y_true: dict[user_id -> set(video_id)] hoặc cấu trúc tương đương
  - y_pred: dict[user_id -> list(video_id)] danh sách được xếp hạng
  - k: int ngưỡng cắt (cutoff)
- Đầu ra:
  - một điểm số float duy nhất cho mỗi chỉ số trong khoảng [0, 1]

Các chỉ số mong đợi:
- recall_at_k
- ndcg_at_k
- hit_rate_at_k
- map_at_k

==================================================
HƯỚNG DẪN SỬ DỤNG CHO CÁC THÀNH VIÊN KHÁC (ALS, SVD, v.v.)
==================================================
Vui lòng không tự viết các vòng lặp đánh giá của riêng bạn trong các
tệp run_xxx.py. Thay vào đó, hãy import các hàm này!

Ví dụ sử dụng:
--------------
from evaluation.metrics import recall_at_k, ndcg_at_k, map_at_k

# 1. Tải Ground Truth (Dữ liệu thực tế) từ test_ground_truth.json
import json
with open("../data/processed/test_ground_truth.json", "r") as f:
    gt_raw = json.load(f)
y_true = {int(k): int(v) for k, v in gt_raw.items()}

# 2. Chuyển đổi DataFrame dự đoán của bạn thành từ điển y_pred
# Logic ví dụ:
# y_pred = {}
# for row in rec_df.itertuples(index=False):
#     y_pred.setdefault(int(row.user_id), []).append(int(row.video_id))

# 3. Tính toán các chỉ số
recall_50 = recall_at_k(y_true, y_pred, k=50)
ndcg_50 = ndcg_at_k(y_true, y_pred, k=50)
map_50 = map_at_k(y_true, y_pred, k=50)

print(f"Recall@50: {recall_50:.4f}, NDCG@50: {ndcg_50:.4f}, MAP@50: {map_50:.4f}")
"""

# File này dùng để chấm điểm các model recommendation.
# Mỗi model sẽ tạo ra danh sách video gợi ý cho từng user.
# File này kiểm tra xem video đúng trong test set có xuất hiện trong danh sách gợi ý không.
#
# Cách hiểu dữ liệu:
# - y_true: đáp án đúng, dạng user_id -> video_id đúng
# - y_pred: dự đoán của model, dạng user_id -> [video_1, video_2, video_3, ...]
# - k: chỉ xét top-k video đầu tiên trong danh sách dự đoán
#
# Ví dụ:
# y_true[5] = 99
# y_pred[5] = [10, 99, 21]
# Với k=3, model dự đoán đúng vì video 99 nằm trong top 3.

import numpy as np


def recall_at_k(y_true: dict[int, int], y_pred: dict[int, list[int]], k: int = 10) -> float:
    """Trả về Recall@k.
    
    Recall@k trong bài này có thể hiểu đơn giản là:
    "Có bao nhiêu user mà video đúng xuất hiện trong top-k gợi ý?"
    
    Vì mỗi user chỉ có 1 video đúng trong ground truth,
    Recall@k ở đây giống HitRate@k.
    """
    vals = []
    for user, item in y_true.items():
        # Lấy top-k video model gợi ý cho user này.
        # Nếu user không có prediction thì dùng list rỗng.
        preds = y_pred.get(user, [])[:k]
        # Nếu video đúng nằm trong top-k thì được 1 điểm, ngược lại 0 điểm.
        vals.append(1.0 if item in preds else 0.0)
    # Lấy trung bình trên tất cả user.
    return float(np.mean(vals)) if vals else 0.0


def ndcg_at_k(y_true: dict[int, int], y_pred: dict[int, list[int]], k: int = 10) -> float:
    """Trả về NDCG@k.
    
    NDCG@k cũng kiểm tra video đúng có trong top-k không,
    nhưng quan tâm thêm vị trí xếp hạng.
    
    Nếu video đúng ở rank 1 -> điểm cao nhất.
    Nếu video đúng ở rank 10 -> vẫn đúng nhưng điểm thấp hơn.
    """
    vals = []
    for user, item in y_true.items():
        preds = y_pred.get(user, [])[:k]
        if item in preds:
            # rank bắt đầu từ 1, nên index 0 sẽ là rank 1.
            rank = preds.index(item) + 1
            # log2(rank + 1) làm điểm giảm dần khi video đúng nằm sâu hơn trong danh sách.
            vals.append(1.0 / np.log2(rank + 1))
        else:
            vals.append(0.0)
    return float(np.mean(vals)) if vals else 0.0


def hit_rate_at_k(y_true: dict[int, int], y_pred: dict[int, list[int]], k: int = 10) -> float:
    """Trả về HitRate@k.
    
    HitRate@k = video đúng có xuất hiện trong top-k hay không.
    Với ground truth chỉ có 1 video đúng/user, HitRate@k giống Recall@k.
    """
    return recall_at_k(y_true, y_pred, k)


def map_at_k(y_true: dict[int, int], y_pred: dict[int, list[int]], k: int = 10) -> float:
    """Trả về MAP@k.
    
    MAP@k ở bài này tương đương lấy điểm 1/rank nếu tìm thấy video đúng.
    
    Ví dụ:
    - video đúng ở rank 1 -> điểm 1/1 = 1.0
    - video đúng ở rank 2 -> điểm 1/2 = 0.5
    - video đúng ở rank 10 -> điểm 1/10 = 0.1
    
    Sau đó lấy trung bình trên tất cả user.
    """
    vals = []
    for user, item in y_true.items():
        preds = y_pred.get(user, [])[:k]
        if item in preds:
            rank = preds.index(item) + 1
            vals.append(1.0 / rank)
        else:
            vals.append(0.0)
    return float(np.mean(vals)) if vals else 0.0


def mrr_at_k(y_true: dict[int, int], y_pred: dict[int, list[int]], k: int = 10) -> float:
    """Trả về MRR@k (tương đương với MAP cho leave-one-out nhưng là thuật ngữ được sử dụng rộng rãi).
    
    MRR = Mean Reciprocal Rank.
    Vì mỗi user chỉ có 1 item đúng, MRR@k giống MAP@k trong file này.
    """
    return map_at_k(y_true, y_pred, k)


def item_coverage_at_k(y_pred: dict[int, list[int]], k: int = 10) -> int:
    """Trả về Absolute Item Coverage@k (số lượng các mục độc nhất được gợi ý).
    
    Coverage đo độ đa dạng của recommendation.
    Nó đếm xem trong top-k của tất cả user có bao nhiêu item khác nhau được gợi ý.
    
    Coverage cao: model gợi ý nhiều loại video khác nhau.
    Coverage thấp: model cứ gợi ý lặp lại vài video phổ biến.
    """
    recommended_items = set()
    for preds in y_pred.values():
        recommended_items.update(preds[:k])
    return len(recommended_items)


# -------------------------------------------------------------
# ĐƯỜNG ỐNG ĐÁNH GIÁ TỰ ĐỘNG
# Chạy trực tiếp script này để quét đệ quy thư mục outputs/model_predictions
# và tạo các chỉ số JSON + biểu đồ so sánh.
# -------------------------------------------------------------
# Phần dưới không chỉ là hàm metric nữa, mà là pipeline tự động:
# - quét thư mục outputs/model_predictions
# - đọc các file *_recommendations.csv/parquet
# - chấm điểm từng model
# - lưu metric ra json/csv
# - vẽ biểu đồ so sánh nếu có matplotlib + seaborn
import json
import argparse
import pandas as pd
from pathlib import Path
import sys

# Đảm bảo thư mục hiện tại nằm trong path để chúng ta có thể import evaluation.metrics
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False
    print("Warning: matplotlib or seaborn not installed. Plotting will be skipped.")


def evaluate_model(pred_path: str, gt_path: str, output_path: str, k_list: list = [10, 20, 50, 100]):
    """
    Giai đoạn 1: Tính toán các chỉ số cho một mô hình đơn lẻ.
    Đọc một tệp dự đoán duy nhất (định dạng CSV hoặc Parquet), so sánh với Ground Truth,
    tính toán các chỉ số đánh giá, và lưu dưới dạng một tệp JSON độc lập.
    """
    # Hàm này chấm điểm cho 1 file prediction của 1 model.
    # Ví dụ: outputs/model_predictions/itemcf_recommendations.parquet
    pred_file = Path(pred_path)
    if not pred_file.exists():
        print(f"Prediction file not found: {pred_path}")
        return None
        
    print(f"Evaluating {pred_file.name}...")

    # Tải Ground Truth (Dữ liệu thực tế)
    # Ground truth là đáp án đúng: mỗi user có video cần dự đoán.
    with open(gt_path, "r") as f:
        gt_raw = json.load(f)
    y_true = {int(k): int(v) for k, v in gt_raw.items()}

    # Tải các dự đoán (Predictions)
    # Prediction có thể là parquet hoặc csv.
    # File thường có các cột: user_id, video_id, score, rank.
    if str(pred_file).endswith('.parquet'):
        rec_df = pd.read_parquet(pred_file, engine='fastparquet')
    else:
        rec_df = pd.read_csv(pred_file)

    # Chuyển bảng prediction thành dict user_id -> list video_id.
    # Chỉ giữ user có trong y_true vì chỉ các user đó mới chấm điểm được.
    y_pred = {}
    for row in rec_df.itertuples(index=False):
        u = int(row.user_id)
        v = int(row.video_id)
        if u in y_true:
            y_pred.setdefault(u, []).append(v)

    # Tính toán chỉ số
    # Sử dụng stem (tên tệp không có phần mở rộng) và áp dụng thay thế để lấy tên mô hình sạch
    # Ví dụ itemcf_recommendations.parquet -> itemcf
    model_name = pred_file.name.replace("_recommendations.cf", "").replace("_recommendations.csv", "").replace("_recommendations.parquet", "").replace(".csv", "").replace(".parquet", "")
    metrics = {"model": model_name}
    
    # Tính metric tại nhiều mốc k.
    for k in k_list:
        metrics[f"recall@{k}"] = recall_at_k(y_true, y_pred, k=k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(y_true, y_pred, k=k)
        metrics[f"mrr@{k}"] = mrr_at_k(y_true, y_pred, k=k)
        metrics[f"coverage@{k}"] = item_coverage_at_k(y_pred, k=k)

    # Lưu vào tệp JSON
    # Lưu metric của model này ra file json riêng.
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"  -> Metrics saved to {Path(output_path).name}")
    return metrics


def generate_markdown_report(summary_df: pd.DataFrame, eval_dir: Path):
    """Tạo báo cáo phân tích định dạng Markdown cho bài viết cuối cùng.
    
    Hàm này tạo file Markdown tổng kết kết quả đánh giá,
    tiện để đọc hoặc đưa vào báo cáo.
    """
    report_path = eval_dir / "evaluation_report.md"
    
    # Sắp xếp các mô hình theo NDCG@50
    sorted_df = summary_df.sort_values(by="ndcg@50", ascending=False)
    best_ndcg_model = sorted_df.iloc[0]["model"]
    best_ndcg_score = sorted_df.iloc[0]["ndcg@50"]
    
    # Chọn model tốt nhất theo Recall@50.
    sorted_df_recall = summary_df.sort_values(by="recall@50", ascending=False)
    best_recall_model = sorted_df_recall.iloc[0]["model"]
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Recommendation Models Evaluation Report\n\n")
        f.write("## 1. Overview\n")
        f.write("This report provides a comprehensive comparison of all recommendation models evaluated in the pipeline.\n\n")
        f.write("### Executive Summary\n")
        f.write(f"- **Best overall ranking model (NDCG@50):** `{best_ndcg_model}` with a score of {best_ndcg_score:.4f}.\n")
        f.write(f"- **Best recall model (Recall@50):** `{best_recall_model}` with a score of {sorted_df_recall.iloc[0]['recall@50']:.4f}.\n\n")
        
        f.write("## 2. Quantitative Comparison Table\n")
        f.write("The following table presents the full metrics across different cutoff points (K).\n\n")
        # Thử sử dụng to_markdown của pandas (yêu cầu thư viện tabulate)
        try:
            f.write(summary_df.to_markdown(index=False) + "\n\n")
        except ImportError:
            # Phương án dự phòng nếu tabulate không khả dụng
            f.write(summary_df.to_csv(index=False) + "\n\n")
        
        f.write("## 3. Visual Analysis\n")
        f.write("Please refer to the following generated charts in this directory:\n")
        f.write("- `model_comparison_bar_plot.png`: Direct comparison of top models at K=50.\n")
        f.write("- `model_comparison_radar.png`: **[NEW]** Multidimensional polygon comparison across Normalized Recall, NDCG, MRR, and Coverage.\n")
        f.write("- `accuracy_vs_diversity_bubble.png`: **[NEW]** Scatter plot demonstrating the trade-off between recommending popular relevant items and diverse niche items.\n")
        f.write("- `recall_trend_plot.png`: Line chart showing how Recall scales as K increases (10 to 100).\n")
        f.write("- `ndcg_trend_plot.png`: Line chart showing how ranking quality (NDCG) behaves across different K values.\n\n")
        
        f.write("## 4. Relative Improvement over Baseline\n")
        f.write("Comparing all models against the fundamental Popularity baseline (percentage improvement):\n\n")
        
        # Nếu có model popularity thì tính phần trăm cải thiện của các model khác so với baseline này.
        if "popularity" in summary_df["model"].values:
            pop_row = summary_df[summary_df["model"] == "popularity"].iloc[0]
            imp_df = summary_df.copy()
            for col in imp_df.columns:
                if col != "model":
                    imp_df[col] = ((imp_df[col] - pop_row[col]) / pop_row[col] * 100).map("{:+.2f}%".format)
            try:
                f.write(imp_df.to_markdown(index=False) + "\n\n")
            except ImportError:
                f.write(imp_df.to_csv(index=False) + "\n\n")
        else:
            f.write("*Popularity baseline not found for comparison.*\n\n")

        f.write("## 5. Conclusion & Insights\n")
        f.write("1. **Tree-based re-ranking** typically provides the highest performance improvements due to complex feature interactions.\n")
        f.write("2. **Matrix Factorization** (ALS/SVD) provides strong collaborative signals but differs widely in item coverage compared to ItemCF.\n")
        f.write("3. **Accuracy vs. Diversity Trade-off**: High scoring models might occasionally suffer from low coverage (popularity bias). Using the bubble chart helps determine the most balanced model.\n")

    print(f"Analytical markdown report generated at: {report_path.name}")


def compare_and_plot_models(eval_dir: Path, all_metrics: list):
    """
    Giai đoạn 2: So sánh mô hình, trực quan hóa và tạo báo cáo bài viết.
    Tạo tệp CSV tóm tắt, nhiều biểu đồ và một tài liệu Markdown phân tích.
    """
    # Hàm này nhận metric của tất cả model,
    # sau đó tạo bảng tổng hợp, report markdown và biểu đồ so sánh.
    if not all_metrics:
        print("No metrics available to compare.")
        return

    print("\n--- Summarizing Model Results ---")
    # Gom metric của nhiều model thành một bảng.
    summary_df = pd.DataFrame(all_metrics)
    summary_path = eval_dir / "all_models_comparison.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary CSV saved to: {summary_path.name}")
    print("\nOverview:")
    print(summary_df.to_string(index=False))

    # Tạo báo cáo Markdown bên trong thư mục con evaluation
    # Tạo report dạng Markdown.
    generate_markdown_report(summary_df, eval_dir)

    # Vẽ các biểu đồ so sánh
    # Nếu máy có thư viện vẽ biểu đồ thì tạo thêm ảnh minh họa.
    if PLOT_AVAILABLE:
        print("\n--- Generating Rich Visualizations for Paper ---")
        sns.set_theme(style="whitegrid", font_scale=1.1)
        
        # Biểu đồ 1: Biểu đồ cột cho K=50
        # Biểu đồ cột so sánh Recall/NDCG/MRR tại K=50.
        try:
            plot_df = summary_df[["model", "recall@50", "ndcg@50", "mrr@50"]].copy()
            plot_df = plot_df.melt(id_vars="model", var_name="Metric", value_name="Score")

            plt.figure(figsize=(10, 6))
            sns.barplot(data=plot_df, x="Metric", y="Score", hue="model", palette="Set2")
            plt.title("Model Comparison (Top-50 Recommendation Performance)", pad=15)
            plt.ylabel("Score")
            plt.xlabel("Evaluation Metric")
            plt.legend(title="Models", bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig(eval_dir / "model_comparison_bar_plot.png", dpi=300)
            plt.close()
            print("Generated: model_comparison_bar_plot.png")
        except KeyError as e:
            print(f"Skipping bar plot generation. {e}")

        # Biểu đồ 4: Biểu đồ phân tán đánh đổi giữa Độ đa dạng và Độ chính xác
        # Biểu đồ trade-off:
        # - trục x: coverage, tức độ đa dạng
        # - trục y: ndcg, tức chất lượng xếp hạng.
        try:
            plt.figure(figsize=(10, 6))
            sns.scatterplot(data=summary_df, x="coverage@50", y="ndcg@50", hue="model", s=250, palette="Set2", style="model")
            
            # Thêm nhãn cho các điểm
            for i, row in summary_df.iterrows():
                plt.text(row["coverage@50"] * 1.01, row["ndcg@50"] * 1.0, row["model"], 
                         horizontalalignment='left', size='small', color='black', weight='semibold')

            plt.title("Accuracy vs. Diversity Trade-off (At K=50)", pad=15)
            plt.ylabel("Accuracy (NDCG@50) -> Higher is Better")
            plt.xlabel("Diversity (Unique Items Recommended) -> Higher is Better")
            plt.legend([],[], frameon=False)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.tight_layout()
            plt.savefig(eval_dir / "accuracy_vs_diversity_bubble.png", dpi=300)
            plt.close()
            print("Generated: accuracy_vs_diversity_bubble.png")
        except KeyError as e:
            print(f"Skipping trade-off plot generation. {e}")

        # Biểu đồ 5: Biểu đồ Radar để so sánh nhiều chiều
        # Biểu đồ radar để nhìn nhiều metric cùng lúc.
        try:
            radar_cols = ["recall@50", "ndcg@50", "mrr@50", "coverage@50"]
            radar_df = summary_df[["model"] + radar_cols].copy()
            
            # Chuẩn hóa Min-Max cho phạm vi biểu đồ Radar [0, 1]
            for col in radar_cols:
                col_min = radar_df[col].min()
                col_max = radar_df[col].max()
                if col_max - col_min > 0:
                    radar_df[col] = (radar_df[col] - col_min) / (col_max - col_min)
                else:
                    radar_df[col] = 1.0

            labels = np.array(['Recall', 'NDCG', 'MRR', 'Coverage (Diversity)'])
            num_vars = len(labels)
            
            angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
            angles += angles[:1]
            
            fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
            
            colors = sns.color_palette("Set2", len(radar_df))
            for i, row in radar_df.iterrows():
                values = row[radar_cols].values.flatten().tolist()
                values += values[:1]
                ax.plot(angles, values, linewidth=2, label=row["model"], color=colors[i])
                ax.fill(angles, values, alpha=0.15, color=colors[i])
                
            ax.set_theta_offset(np.pi / 2)
            ax.set_theta_direction(-1)
            ax.set_thetagrids(np.degrees(angles[:-1]), labels)
            plt.title("Multidimensional Comparison (Min-Max Scaled at K=50)", pad=20, y=1.08)
            plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
            plt.tight_layout()
            plt.savefig(eval_dir / "model_comparison_radar.png", dpi=300)
            plt.close()
            print("Generated: model_comparison_radar.png")
        except Exception as e:
            print(f"Skipping radar chart generation. {e}")

        # Hàm bổ trợ cho Biểu đồ 2 & 3: Đường xu hướng
        # Hàm phụ để vẽ đường xu hướng theo K.
        # Ví dụ Recall thay đổi thế nào khi K tăng từ 10 lên 100.
        def plot_trend_line(metric_prefix: str, output_filename: str, title: str):
            columns = ["model"] + [f"{metric_prefix}@{k}" for k in [10, 20, 50, 100] if f"{metric_prefix}@{k}" in summary_df.columns]
            if len(columns) <= 1:
                return
            
            trend_df = summary_df[columns].copy()
            # Đổi tên cột thành các giá trị K để đại diện cho trục hoành
            rename_map = {f"{metric_prefix}@{k}": k for k in [10, 20, 50, 100] if f"{metric_prefix}@{k}" in summary_df.columns}
            trend_df.rename(columns=rename_map, inplace=True)
            trend_df = trend_df.melt(id_vars="model", var_name="K", value_name="Score")
            
            plt.figure(figsize=(8, 5))
            sns.lineplot(data=trend_df, x="K", y="Score", hue="model", marker="o", linewidth=2.5, markersize=8, palette="Set2")
            plt.title(title, pad=15)
            plt.ylabel(f"{metric_prefix.upper()} Score")
            plt.xlabel("Cutoff (K)")
            plt.xticks([10, 20, 50, 100])
            plt.legend(title="Models", bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig(eval_dir / output_filename, dpi=300)
            plt.close()
            print(f"Generated: {output_filename}")

        plot_trend_line("recall", "recall_trend_plot.png", "Recall Trend (K=10 to 100)")
        plot_trend_line("ndcg", "ndcg_trend_plot.png", "NDCG Trend (K=10 to 100)")


def main():
    # Điểm bắt đầu khi chạy trực tiếp:
    # python evaluation/metrics.py
    parser = argparse.ArgumentParser(description="Evaluate & Compare Models")
    parser.add_argument("--gt", default=PROJECT_ROOT / "data/processed/test_ground_truth.json", help="Path to ground truth json")
    parser.add_argument("--preds_dir", default=PROJECT_ROOT / "outputs/model_predictions", help="Directory containing model predictions")
    parser.add_argument("--eval_dir", default=PROJECT_ROOT / "outputs/evaluation", help="Directory to save evaluation results")
    args = parser.parse_args()

    preds_dir = Path(args.preds_dir)
    eval_dir = Path(args.eval_dir)
    gt_path = Path(args.gt)

    if not preds_dir.exists():
        print(f"Predictions directory not found: {preds_dir}")
        return

    # Tạo thư mục output evaluation nếu chưa có.
    eval_dir.mkdir(parents=True, exist_ok=True)

    print("===== PHASE 1: EVALUATE INDIVIDUAL MODELS =====")
    # Tìm tất cả các tệp dự đoán (.cf, .csv, v.v.)
    # Tìm tất cả file prediction theo mẫu *_recommendations.*
    pred_files = list(preds_dir.glob("*_recommendations.*"))
    all_metrics = []
    if not pred_files:
        print(f"No prediction files found in {preds_dir}")
    else:
        for pred_file in pred_files:
            # Trích xuất tiền tố tên mô hình
            # Lấy tên model từ tên file.
            model_name = pred_file.name.replace("_recommendations.cf", "").replace("_recommendations.csv", "").replace("_recommendations.parquet", "").replace(".csv", "").replace(".parquet", "")
            
            # Tạo thư mục con riêng cho từng mô hình
            # Mỗi model có một thư mục riêng để lưu json metric.
            model_eval_dir = eval_dir / model_name
            model_eval_dir.mkdir(parents=True, exist_ok=True)
            output_json = model_eval_dir / f"{model_name}_metrics.json"
            
            # Tính toán chỉ số cho từng mô hình
            # Chấm điểm cho model hiện tại.
            metrics = evaluate_model(pred_file, gt_path, output_json)
            if metrics:
                all_metrics.append(metrics)

    print("\n===== PHASE 2: COMPARE & PLOT =====")
    # So sánh, tóm tắt và vẽ biểu đồ dựa trên các chỉ số thu thập được
    # Sau khi có metric của từng model, tạo bảng/biểu đồ/report tổng hợp.
    compare_and_plot_models(eval_dir, all_metrics)


if __name__ == "__main__":
    main()
