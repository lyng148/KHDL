"""Mô hình lọc cộng tác dựa trên SVD cho phản hồi ẩn.

Các tham số có thể tinh chỉnh được để lộ có chủ ý để các script chạy có thể thực hiện
tìm kiếm siêu tham số một cách hệ thống.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import diags
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


@dataclass
class SVDModel:
    """Bộ chứa cho các artifact SVD đã huấn luyện."""

    train_matrix: sp.csr_matrix
    # (n_users, k) – nhân tử người dùng được quy đổi theo các trị riêng (singular values)
    U: np.ndarray
    Vt: np.ndarray          # (k, n_items) – nhân tử mục
    item_popularity: np.ndarray


def _preprocess(
    x: sp.csr_matrix,
    use_idf: bool = True,
    normalize_rows: bool = True,
) -> sp.csr_matrix:
    """Làm sạch và gán trọng số cho ma trận người dùng-mục trước khi phân tích SVD.

    Các bước (khớp với tiền xử lý trong notebook):
    1. Loại bỏ các giá trị không rõ ràng còn sót lại từ lưu trữ thưa.
    2. Nhị phân hóa – tín hiệu phản hồi ẩn thể hiện sự tương tác, không phải số lượng.
    3. Gán trọng số cột IDF – giảm trọng số các mục phổ biến toàn cục để
       mô hình tập trung vào sở thích cá nhân thay vì mức độ phổ biến.
    4. Chuẩn hóa hàng L2 – cân bằng mức độ hoạt động của người dùng để các người dùng
       hoạt động mạnh không chi phối không gian ẩn.
    """
    x = x.copy().astype(np.float32)
    x.eliminate_zeros()

    # Nhị phân hóa: phản hồi ẩn chỉ cho biết liệu người dùng có tương tác hay không
    x.data = np.ones_like(x.data, dtype=np.float32)

    if use_idf:
        item_freq = np.array((x > 0).sum(axis=0)).flatten().astype(np.float32)
        idf = np.log1p(x.shape[0] / (item_freq + 1.0)).astype(np.float32)
        x = x.dot(diags(idf))

    if normalize_rows:
        x = normalize(x, norm="l2", axis=1)

    return x


def train(
    interactions: sp.csr_matrix,
    n_components: int = 100,
    random_state: int = 42,
    use_idf: bool = True,
    normalize_rows: bool = True,
) -> SVDModel:
    """Khớp mô hình Truncated SVD trên ma trận tương tác người dùng-mục.

    Tham số
    ----------
    interactions:
        Ma trận CSR người dùng-mục (tần suất thô hoặc nhị phân).
    n_components:
        Số lượng nhân tử ẩn (k). k lớn hơn sẽ nắm bắt được nhiều phương sai hơn nhưng
        có nguy cơ quá khớp. Phạm vi tìm kiếm lưới được khuyến nghị: 1–300.
    random_state:
        Seed cho khả năng tái lập của TruncatedSVD.
    use_idf:
        Áp dụng trọng số cột IDF để giảm trọng số các mục phổ biến toàn cục.
    normalize_rows:
        Chuẩn hóa L2 cho các hàng người dùng để các người dùng hoạt động mạnh không
        chi phối không gian ẩn.
    """
    if not sp.isspmatrix_csr(interactions):
        interactions = interactions.tocsr()

    x = interactions.astype(np.float32, copy=True)
    x.eliminate_zeros()

    x_prep = _preprocess(x, use_idf=use_idf, normalize_rows=normalize_rows)

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    # (n_users, k), đã được quy đổi theo các trị riêng
    U = svd.fit_transform(x_prep)
    Vt = svd.components_            # (k, n_items)

    item_popularity = np.bincount(
        x.indices, minlength=x.shape[1]).astype(np.float32)

    return SVDModel(train_matrix=x, U=U, Vt=Vt, item_popularity=item_popularity)


def predict(
    model: SVDModel,
    user_ids=None,
    k: int = 10,
    popularity_penalty_gamma: float = 0.0,
) -> pd.DataFrame:
    """Tạo gợi ý top-k mục cho mỗi người dùng.

    Tham số
    ----------
    model:
        Artifact SVDModel đã huấn luyện.
    user_ids:
        Danh sách lặp các chỉ mục hàng người dùng để tính điểm. Mặc định là tất cả
        người dùng có mặt trong ma trận huấn luyện.
    k:
        Số lượng gợi ý cho mỗi người dùng.
    popularity_penalty_gamma:
        Nếu > 0, phạt các mục phổ biến bằng cách chia điểm số cho
        log(1 + pop)^gamma, tương tự như hình phạt phổ biến của ItemCF.
    """
    x = model.train_matrix
    item_popularity = model.item_popularity

    if user_ids is None:
        user_ids = np.arange(x.shape[0], dtype=np.int64)
    else:
        user_ids = np.asarray(list(user_ids), dtype=np.int64)

    n_items = x.shape[1]
    cand = min(k, n_items)

    # Tính điểm cho tất cả người dùng truy vấn bằng một phép nhân ma trận duy nhất: (n_query, k) @ (k, n_items)
    U_sub = model.U[user_ids]
    scores = U_sub @ model.Vt       # (n_query, n_items)

    if popularity_penalty_gamma > 0.0:
        pop_penalty = np.power(
            np.log1p(item_popularity + 1.0), popularity_penalty_gamma
        ).astype(np.float32)
        pop_penalty[pop_penalty == 0.0] = 1.0
        scores = scores / pop_penalty[np.newaxis, :]

    # Che các mục đã thấy trong huấn luyện
    seen_mask = x[user_ids].toarray().astype(bool)
    scores[seen_mask] = -np.inf

    rec_rows = []

    for i, u in enumerate(user_ids):
        row_scores = scores[i]

        valid_mask = np.isfinite(row_scores)
        if not np.any(valid_mask):
            continue

        top_idx = np.argpartition(row_scores, -cand)[-cand:]
        top_idx = top_idx[np.argsort(-row_scores[top_idx])]

        rank = 1
        for item_idx in top_idx:
            score = float(row_scores[item_idx])
            if not np.isfinite(score):
                continue
            rec_rows.append(
                {
                    "user_id": int(u),
                    "video_id": int(item_idx),
                    "score": score,
                    "rank": rank,
                }
            )
            rank += 1
            if rank > k:
                break

    return pd.DataFrame(rec_rows, columns=["user_id", "video_id", "score", "rank"])
