"""Mô hình ALS (phân tích nhân tử ma trận ẩn) cho phản hồi ẩn.

Triển khai này tuân theo phương pháp bình phương tối thiểu xen kẽ (ALS)
kiểu Hu, Koren & Volinsky tiêu chuẩn với trọng số tin cậy:

    c_ui = 1 + alpha * r_ui

trong đó ``r_ui`` là tín hiệu ẩn không âm như thời gian xem.

Hợp đồng I/O (tối giản):
- Đầu vào cho ``train``:
    - interactions: ``scipy.sparse.csr_matrix`` có hình dạng [n_users, n_items]
      với cường độ tương tác không âm.
- Đầu ra của ``train``:
    - ALSModel với các nhân tử ẩn của người dùng và mục.
- Đầu vào cho ``predict``:
    - ALSModel đã huấn luyện
    - ma trận tương tác tùy chọn (để loại bỏ các mục đã xem)
    - danh sách lặp id người dùng và ngưỡng cắt top-k.
- Đầu ra của ``predict``:
    - pandas DataFrame với các cột [user_id, video_id, score, rank].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class ALSModel:
    """Bộ chứa cho các artifact ALS đã huấn luyện."""

    user_factors: np.ndarray  # hình dạng [n_users, n_factors]
    item_factors: np.ndarray  # hình dạng [n_items, n_factors]
    alpha: float
    regularization: float


def _least_squares_step(
    interactions: sp.csr_matrix,
    X: np.ndarray,
    Y: np.ndarray,
    alpha: float,
    regularization: float,
) -> np.ndarray:
    """Một nửa bước ALS: giải tìm X khi cố định Y.

    Bước này sử dụng công thức hiệu quả bằng cách tái sử dụng số hạng YᵀY dày đặc và
    thêm các hiệu chỉnh trên từng hàng dựa trên các phần tử tin cậy phi không.
    """
    if not sp.isspmatrix_csr(interactions):
        interactions = interactions.tocsr()

    num_rows = interactions.shape[0]
    num_factors = Y.shape[1]

    Y = Y.astype(np.float32, copy=False)
    X_new = np.zeros((num_rows, num_factors), dtype=np.float32)

    YtY = Y.T @ Y
    I = np.eye(num_factors, dtype=np.float32)

    indptr = interactions.indptr
    indices = interactions.indices
    data = interactions.data.astype(np.float32, copy=False)

    for row in range(num_rows):
        start = indptr[row]
        end = indptr[row + 1]

        if start == end:
            # Hàng không có tương tác nào sẽ giữ các nhân tử mặc định toàn không.
            continue

        item_indices = indices[start:end]
        r = data[start:end]

        # Trọng số tin cậy c_ui = 1 + alpha * r_ui
        c = 1.0 + alpha * r
        cu_minus_1 = c - 1.0

        # Nhân tử ẩn của các mục mà hàng này đã tương tác
        Y_u = Y[item_indices]  # hình dạng [nnz, num_factors]

        # A = YᵀY + Yᵀ (C_u - I) Y + λI
        A = YtY + (Y_u.T * cu_minus_1) @ Y_u + regularization * I
        # b = Yᵀ C_u p_u, với p_u = 1 cho tất cả các phần tử phi không
        b = Y_u.T @ c

        X_new[row] = np.linalg.solve(A, b).astype(np.float32)

    return X_new


def train(
    interactions: sp.spmatrix,
    n_factors: int = 64,
    regularization: float = 0.1,
    alpha: float = 40.0,
    n_iters: int = 15,
    random_state: int | None = 42,
) -> ALSModel:
    """Huấn luyện mô hình phân tích nhân tử kiểu ALS trên ma trận ẩn.

    Tham số
    ----------
    interactions:
        Ma trận phản hồi ẩn người dùng–mục (ưu tiên CSR). Các giá trị phải là
        không âm và mã hóa cường độ tương tác (ví dụ: log thời gian xem).
    n_factors:
        Số chiều của không gian ẩn.
    regularization:
        Cường độ chuẩn hóa L2 λ áp dụng cho các nhân tử người dùng và mục.
    alpha:
        Tham số tỷ lệ tin cậy trong c_ui = 1 + alpha * r_ui.
    n_iters:
        Số vòng lặp tối ưu hóa xen kẽ.
    random_state:
        Seed cho trình tạo số ngẫu nhiên (để đảm bảo khả năng tái lập).
    """
    if not sp.isspmatrix_csr(interactions):
        interactions = interactions.tocsr()
    interactions = interactions.astype(np.float32)

    num_users, num_items = interactions.shape

    if num_users == 0 or num_items == 0:
        raise ValueError("interactions matrix must be non‑empty.")

    rng = np.random.default_rng(random_state)
    user_factors = 0.01 * rng.standard_normal(
        size=(num_users, n_factors),
        dtype=np.float32,
    )
    item_factors = 0.01 * rng.standard_normal(
        size=(num_items, n_factors),
        dtype=np.float32,
    )

    for _ in range(n_iters):
        # Fix items, solve for users.
        user_factors = _least_squares_step(
            interactions=interactions,
            X=user_factors,
            Y=item_factors,
            alpha=alpha,
            regularization=regularization,
        )
        # Fix users, solve for items (transpose view).
        item_factors = _least_squares_step(
            interactions=interactions.T.tocsr(),
            X=item_factors,
            Y=user_factors,
            alpha=alpha,
            regularization=regularization,
        )

    return ALSModel(
        user_factors=user_factors,
        item_factors=item_factors,
        alpha=alpha,
        regularization=regularization,
    )


def predict(
    model: ALSModel,
    interactions: sp.csr_matrix | None = None,
    user_ids: Iterable[int] | None = None,
    k: int = 10,
) -> pd.DataFrame:
    """Trả về gợi ý top-k từ các nhân tử ẩn.

    Tham số
    ----------
    model:
        ALSModel đã huấn luyện.
    interactions:
        Ma trận CSR tùy chọn có cùng hình dạng được sử dụng lúc huấn luyện. Nếu
        được cung cấp, các mục người dùng đã tương tác sẽ bị loại trừ
        khỏi danh sách gợi ý của người dùng đó.
    user_ids:
        Danh sách lặp các chỉ mục người dùng (bắt đầu từ 0). Nếu là None, tất cả người dùng sẽ được tính điểm.
    k:
        Số lượng mục gợi ý cho mỗi người dùng.
    """
    user_factors = model.user_factors
    item_factors = model.item_factors

    num_users, num_factors = user_factors.shape
    num_items = item_factors.shape[0]

    if interactions is not None:
        interactions = interactions.tocsr()
        if interactions.shape[0] != num_users or interactions.shape[1] != num_items:
            raise ValueError(
                "interactions shape does not match model factors: "
                f"{interactions.shape} vs ({num_users}, {num_items})",
            )

    if user_ids is None:
        user_ids_arr = np.arange(num_users, dtype=np.int64)
    else:
        user_ids_arr = np.asarray(list(user_ids), dtype=np.int64)

    rec_rows: list[dict[str, float | int]] = []

    for u in user_ids_arr:
        if u < 0 or u >= num_users:
            continue

        user_vec = user_factors[u]  # hình dạng [num_factors]
        # Vector điểm số dày đặc trên tất cả các mục.
        scores = item_factors @ user_vec

        if interactions is not None:
            seen = interactions[u].indices
            if seen.size > 0:
                scores = scores.copy()
                scores[seen] = -np.inf

        if not np.any(np.isfinite(scores)):
            continue

        cand = min(k, num_items)
        top_idx = np.argpartition(scores, -cand)[-cand:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        rank = 1
        for item_idx in top_idx:
            score = float(scores[item_idx])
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
