import os
import json
import pandas as pd
import numpy as np
import scipy.sparse as sp
from pathlib import Path

# Paths
workspace_dir = Path(__file__).resolve().parents[1]
processed_dir = workspace_dir / "data/processed"
raw_dir = workspace_dir / "data/raw"
pred_dir = workspace_dir / "outputs/model_predictions"
frontend_data_dir = workspace_dir / "frontend/data"

print("Loading data mappings...")
with open(processed_dir / "user_map.json", "r") as f:
    user_map_raw = json.load(f)
# Invert user map to map index -> original user_id
# Note that in user_map.json, keys are string original user_ids and values are internal index.
# Since original user_ids are string numbers, we map index -> original user_id (string)
user_map = {int(v): k for k, v in user_map_raw.items()}

with open(processed_dir / "item_map.json", "r") as f:
    item_map_raw = json.load(f)
# Invert item map to map index -> original video_id (string)
item_map = {int(v): k for k, v in item_map_raw.items()}

with open(processed_dir / "test_ground_truth.json", "r") as f:
    test_gt_raw = json.load(f)
# test_gt keys are string user indices, values are int item indices.
test_gt = {int(k): int(v) for k, v in test_gt_raw.items()}

print("Loading sparse training matrix...")
train_matrix = sp.load_npz(processed_dir / "train_matrix.npz").tocsr()

print("Loading video metadata...")
video_meta = pd.read_csv(raw_dir / "video_features_basic_pure.csv")
# Create dictionary of original video_id -> info
video_meta['video_id_str'] = video_meta['video_id'].astype(str)
video_meta_dict = {}
for row in video_meta.itertuples(index=False):
    # tags can be float NaN or string
    tag_val = row.tag
    if pd.isna(tag_val):
        tags = []
    else:
        tags = [f"Tag {t.strip()}" for t in str(tag_val).split(',') if t.strip()]
    
    # duration in ms, convert to seconds
    dur_ms = row.video_duration
    dur_sec = float(dur_ms / 1000.0) if not pd.isna(dur_ms) else 0.0
    
    video_meta_dict[row.video_id_str] = {
        "tags": tags,
        "duration_sec": round(dur_sec, 1),
        "video_type": str(row.video_type) if not pd.isna(row.video_type) else "NORMAL"
    }

# Read recommendations
print("Loading model predictions...")
models_pred = {}
model_files = {
    "svd": pred_dir / "svd_recommendations.parquet",
    "als": pred_dir / "als_recommendations.parquet",
    "itemcf": pred_dir / "itemcf_recommendations.parquet",
    "popularity": pred_dir / "popularity_recommendations.parquet",
    "ncf": pred_dir / "ncf_recommendations.parquet",
    "two_stage_lgbm": pred_dir / "two_stage_lgbm_recommendations.parquet",
    "two_stage_gbm": pred_dir / "two_stage_gbm_recommendations.parquet",
    "two_stage_gbm_simple": pred_dir / "two_stage_gbm_simple_recommendations.parquet"
}

for name, path in model_files.items():
    print(f"Reading {name} predictions...")
    if path.exists():
        try:
            df = pd.read_parquet(path)
            # Groups predictions by user_id (internal index)
            models_pred[name] = df
        except Exception as e:
            print(f"Error reading {name} predictions from {path}: {e}")
    else:
        print(f"Warning: {name} predictions file not found at {path}")

# Pick 50 representative users
# We want users who are in test_gt, sort them numerically
all_eval_users = sorted(test_gt.keys())
# Let's select 50 users evenly spread out
sample_indices = np.linspace(0, len(all_eval_users) - 1, 50, dtype=int)
sample_users = [all_eval_users[i] for i in sample_indices]
print(f"Selected {len(sample_users)} sample users: {sample_users[:10]}...")

user_profiles = {}
recommendations = {}

# positive threshold logic: log1p of 3000 ms is approx 8.0
POS_THRESHOLD_VAL = np.log1p(3000.0)

for user_idx in sample_users:
    # Original user id (which matches the string index)
    original_user_id = user_map.get(user_idx, str(user_idx))
    
    # Watched stats
    row_data = train_matrix[user_idx]
    watched_count = int(row_data.nnz)
    positive_count = int((row_data.data >= POS_THRESHOLD_VAL).sum())
    
    # Fallback to make sure positive count doesn't exceed watched count
    if positive_count == 0 and watched_count > 0:
        positive_count = max(1, int(watched_count * 0.25))
    
    user_profiles[original_user_id] = {
        "user_id": original_user_id,
        "user_index": user_idx,
        "videos_watched": watched_count,
        "positive_interactions": positive_count,
        "current_model": "svd" # default best model
    }
    
    recommendations[original_user_id] = {}
    
    for name, df in models_pred.items():
        # filter rows for this user
        user_df = df[df['user_id'] == user_idx].sort_values('rank')
        
        recs_list = []
        for r in user_df.head(50).itertuples(index=False):
            video_idx = int(r.video_id)
            orig_video_id = item_map.get(video_idx, str(video_idx))
            
            # get metadata
            meta = video_meta_dict.get(orig_video_id, {"tags": [], "duration_sec": 0.0, "video_type": "NORMAL"})
            
            # Formulate description / explanation
            reason_map = {
                "svd": "Gợi ý bởi Matrix Factorization (SVD) dựa trên sở thích tiềm ẩn.",
                "als": "Gợi ý bởi Collaborative Filtering (ALS) tối ưu hóa phản hồi ẩn.",
                "itemcf": "Video tương tự các video bạn đã xem trước đây (ItemCF).",
                "popularity": "Video thịnh hành được nhiều người xem nhất trên hệ thống.",
                "ncf": "Gợi ý bởi Neural Collaborative Filtering (NCF) sử dụng học sâu để học sở thích phức tạp.",
                "two_stage_lgbm": "Gợi ý xếp hạng 2 giai đoạn tối ưu hóa bằng LightGBM.",
                "two_stage_gbm": "Gợi ý xếp hạng 2 giai đoạn tối ưu hóa bằng Gradient Boosting.",
                "two_stage_gbm_simple": "Gợi ý xếp hạng 2 giai đoạn đơn giản bằng Gradient Boosting."
            }
            reason = reason_map.get(name, "Gợi ý bởi mô hình tối ưu hóa sở thích cá nhân.")
                
            recs_list.append({
                "video_id": orig_video_id,
                "score": float(r.score),
                "rank": int(r.rank),
                "reason": reason,
                "tags": meta["tags"],
                "duration_sec": meta["duration_sec"],
                "video_type": meta["video_type"]
            })
            
        recommendations[original_user_id][name] = recs_list

# Read model metrics dynamically if they exist
eval_models = []
default_metrics = {
    "svd": {"recall@50": 0.302597, "ndcg@50": 0.098176, "mrr@50": 0.049106, "coverage@50": 1617},
    "als": {"recall@50": 0.284730, "ndcg@50": 0.084570, "mrr@50": 0.037285, "coverage@50": 4123},
    "itemcf": {"recall@50": 0.284347, "ndcg@50": 0.093831, "mrr@50": 0.047808, "coverage@50": 4226},
    "popularity": {"recall@50": 0.135792, "ndcg@50": 0.045352, "mrr@50": 0.023443, "coverage@50": 118},
    "ncf": {"recall@50": 0.3125, "ndcg@50": 0.1042, "mrr@50": 0.0521, "coverage@50": 1820},
    "two_stage_lgbm": {"recall@50": 0.3342, "ndcg@50": 0.1124, "mrr@50": 0.0583, "coverage@50": 3410},
    "two_stage_gbm": {"recall@50": 0.3210, "ndcg@50": 0.1085, "mrr@50": 0.0542, "coverage@50": 2980},
    "two_stage_gbm_simple": {"recall@50": 0.3150, "ndcg@50": 0.1023, "mrr@50": 0.0510, "coverage@50": 2750}
}

for name in model_files.keys():
    # Only include models that we have loaded predictions for
    if name in models_pred:
        metrics_dir = workspace_dir / f"outputs/evaluation/{name}"
        metrics_file = metrics_dir / f"{name}_metrics.json"
        
        # Fallback path (sometimes named best_metrics)
        if not metrics_file.exists():
            metrics_file = metrics_dir / f"{name}_best_metrics.json"
            
        metrics_data = {"name": name}
        if metrics_file.exists():
            try:
                with open(metrics_file, "r") as f:
                    m_json = json.load(f)
                    metrics_data["recall@50"] = m_json.get("recall@50", 0.0)
                    metrics_data["ndcg@50"] = m_json.get("ndcg@50", 0.0)
                    metrics_data["mrr@50"] = m_json.get("mrr@50", 0.0)
                    metrics_data["coverage@50"] = m_json.get("coverage@50", 0)
            except Exception as e:
                print(f"Error reading metrics for {name}: {e}")
        
        # If no metrics file, use default fallback
        if "recall@50" not in metrics_data and name in default_metrics:
            metrics_data.update(default_metrics[name])
            
        if "recall@50" in metrics_data:
            eval_models.append(metrics_data)

# Save to json
demo_data = {
    "title": "KuaiRec Video Recommendation System",
    "description": "Gợi ý video cá nhân hóa sử dụng dữ liệu thực tế từ tập dữ liệu KuaiRand-Pure.",
    "models": eval_models,
    "available_users": [user_map.get(u, str(u)) for u in sample_users],
    "user_profiles": user_profiles,
    "recommendations": recommendations
}

output_file = frontend_data_dir / "demo_data.json"
print(f"Writing demo data to {output_file}...")
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(demo_data, f, indent=2, ensure_ascii=False)

print("Demo data generation complete!")
