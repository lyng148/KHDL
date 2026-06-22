"""Mô hình lọc cộng tác dựa trên mục (Item-based collaborative filtering) cho phản hồi ẩn.

Các tham số có thể tinh chỉnh được để lộ có chủ ý để các script chạy có thể thực hiện
tìm kiếm siêu tham số một cách hệ thống.
"""

# Ý tưởng rất ngắn gọn của file này:
# 1. Dữ liệu đầu vào là ma trận user-item:
#    - hàng = user
#    - cột = video/item
#    - ô khác 0 = user đó đã xem/tương tác với video đó
# 2. Model không học "user giống user", mà học "video giống video".
#    Ví dụ: nhiều người xem video A cũng xem video B -> A và B được coi là giống nhau.
# 3. Khi cần gợi ý cho một user:
#    - lấy các video user đã xem
#    - tìm các video giống với chúng
#    - bỏ các video user đã xem rồi
#    - trả về top-k video có điểm cao nhất

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class ItemCFModel:
    """Bộ chứa cho các artifact ItemCF đã huấn luyện."""

    # Ma trận user-item đã dùng để train.
    # Mỗi hàng là 1 user, mỗi cột là 1 item/video, giá trị khác 0 nghĩa là user đã tương tác.
    train_matrix: sp.csr_matrix
    # Ma trận item-item similarity.
    # similarity[i, j] càng lớn thì item i và item j càng giống nhau theo hành vi người dùng.
    similarity: sp.csr_matrix
    # Độ phổ biến của từng item, thường là số user đã tương tác với item đó.
    # Mảng này dùng để phạt bớt các item quá phổ biến khi predict nếu cần.
    item_popularity: np.ndarray


def _apply_significance_weight(
    sim: sp.csr_matrix,
    co_counts: sp.csr_matrix,
    beta: float,
) -> sp.csr_matrix:
    """Áp dụng trọng số ý nghĩa (significance weighting) bằng cách sử dụng các tra cứu đồng xuất hiện được căn chỉnh.
    
    beta là "mức phạt" cho những cặp item có quá ít bằng chứng.
    
    Ví dụ item A và item B có vẻ giống nhau, nhưng chỉ có 1 user cùng xem cả hai.
    Trường hợp này chưa chắc đáng tin, có thể chỉ là trùng hợp.
    
    Công thức phạt là: co / (co + beta)
    - co = số user cùng xem cả 2 item
    - beta càng lớn -> phạt càng mạnh
    - beta = 0 -> không phạt gì cả
    
    Ví dụ beta = 10:
    - co = 1   -> hệ số phạt = 1 / (1 + 10) = 0.09, giảm rất mạnh
    - co = 100 -> hệ số phạt = 100 / (100 + 10) = 0.91, gần như giữ nguyên
    """
    if beta <= 0.0:
        return sim

    # Chuyển về CSR để đọc từng hàng nhanh bằng indptr/indices/data.
    # copy=True để không làm thay đổi ma trận sim gốc ở bên ngoài hàm.
    sim = sim.tocsr(copy=True)
    co_counts = co_counts.tocsr()

    # Duyệt từng hàng của ma trận similarity.
    # Mỗi hàng tương ứng với 1 item, các cột khác 0 là các item hàng xóm của nó.
    for row in range(sim.shape[0]):
        start = sim.indptr[row]
        end = sim.indptr[row + 1]
        if start == end:
            continue

        # cols là danh sách item có similarity với item row.
        cols = sim.indices[start:end]
        # Lấy số lần item row và các item trong cols cùng được user tương tác.
        # co càng cao thì similarity càng đáng tin.
        co = np.asarray(co_counts[row, cols].toarray()).ravel().astype(np.float32)
        # Nhân similarity với hệ số phạt.
        # Cặp item ít user cùng xem sẽ bị giảm điểm nhiều hơn.
        sim.data[start:end] *= co / (co + beta)
    return sim


def _row_topk(sparse_mat: sp.csr_matrix, topk: int) -> sp.csr_matrix:
    """Chỉ giữ lại top-k giá trị lớn nhất trên mỗi hàng trong ma trận CSR.
    
    Hàm này giống như "lọc bạn thân nhất" cho mỗi item.
    Mỗi item có thể giống rất nhiều item khác, nhưng ta chỉ giữ top-k item giống nhất.
    Nhờ vậy model nhẹ hơn và dự đoán nhanh hơn.
    Các list này sẽ gom lại tọa độ (row, col, value) của những phần tử được giữ.
    Sau đó dùng chung để tạo lại ma trận sparse mới.
    """
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    # Với mỗi item, chỉ giữ top-k item giống nhất.
    # Làm vậy giúp ma trận similarity nhỏ hơn và predict nhanh hơn.
    for row in range(sparse_mat.shape[0]):
        start = sparse_mat.indptr[row]
        end = sparse_mat.indptr[row + 1]
        row_cols = sparse_mat.indices[start:end]
        row_vals = sparse_mat.data[start:end]

        # Hàng rỗng nghĩa là item này không có hàng xóm nào.
        if row_vals.size == 0:
            continue

        # Nếu số hàng xóm nhiều hơn topk, argpartition lấy nhanh top-k giá trị lớn nhất
        # mà không cần sắp xếp toàn bộ hàng.
        if row_vals.size > topk:
            keep_idx = np.argpartition(row_vals, -topk)[-topk:]
            row_cols = row_cols[keep_idx]
            row_vals = row_vals[keep_idx]

        # Sau khi đã lấy top-k, sắp xếp giảm dần để hàng xóm tốt nhất nằm trước.
        order = np.argsort(-row_vals)
        row_cols = row_cols[order]
        row_vals = row_vals[order]

        # Lưu lại các phần tử của hàng hiện tại vào 3 list tọa độ.
        rows.extend([row] * row_vals.size)
        cols.extend(row_cols.tolist())
        vals.extend(row_vals.tolist())

    # Tạo lại CSR matrix chỉ gồm top-k mỗi hàng.
    return sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=sparse_mat.shape,
        dtype=np.float32,
    )


def _apply_iuf(x: sp.csr_matrix) -> sp.csr_matrix:
    """Áp dụng tần suất người dùng nghịch đảo (inverse user frequency) để giảm trọng số các mục phổ biến toàn cục.
    
    Hàm này giảm ảnh hưởng của item quá phổ biến.
    Ví dụ video "ai cũng xem" không nói nhiều về sở thích riêng của user,
    nên không nên để nó kéo recommendation quá mạnh.
    IUF = Inverse User Frequency, ý tưởng giống IDF trong search.
    Item nào quá phổ biến sẽ bị giảm trọng số, vì nó không nói lên sở thích riêng của user nhiều.
    """
    x = x.tocsr(copy=True)
    n_users = x.shape[0]

    # item_df[j] = số user đã tương tác với item j.
    # x.indices trong CSR chứa các chỉ số cột của phần tử khác 0.
    item_df = np.bincount(x.indices, minlength=x.shape[1]).astype(np.float32)
    # log1p giúp công thức ổn định hơn; maximum tránh chia cho 0 với item chưa ai xem.
    iuf = np.log1p(n_users / np.maximum(item_df, 1.0)).astype(np.float32)

    # Nhân từng interaction của user với trọng số IUF của item tương ứng.
    for u in range(x.shape[0]):
        start = x.indptr[u]
        end = x.indptr[u + 1]
        if start == end:
            continue
        cols = x.indices[start:end]
        x.data[start:end] *= iuf[cols]

    return x


def _bm25_weight(x: sp.csr_matrix, bm25_k1: float, bm25_b: float) -> sp.csr_matrix:
    """Áp dụng trọng số tương tự BM25 trước khi tính toán độ tương đồng.
    
    BM25 là một cách chấm trọng số trước khi tính similarity.
    Bạn có thể hiểu đơn giản:
    - item quá phổ biến -> giảm bớt sức nặng
    - user xem quá nhiều item -> cũng giảm bớt sức ảnh hưởng
    Mục tiêu là để similarity không bị lệch bởi các user/item quá "to".
    BM25 là cách gán trọng số quen thuộc trong Information Retrieval.
    Ở đây nó giúp cân bằng giữa item phổ biến/ít phổ biến và user xem nhiều/xem ít.
    """
    x = x.tocsr(copy=True)
    n_users, n_items = x.shape

    # item_df[j] = số user có tương tác với item j.
    item_df = np.bincount(x.indices, minlength=n_items).astype(np.float32)
    # idf cao với item hiếm, thấp với item quá phổ biến.
    idf = np.log((n_users - item_df + 0.5) / (item_df + 0.5))
    # Nếu idf âm thì đưa về 0 để không tạo trọng số âm.
    idf = np.maximum(idf, 0.0).astype(np.float32)

    # user_len[u] = số item user u đã tương tác.
    # avg_len dùng để chuẩn hóa: user xem quá nhiều không nên áp đảo similarity.
    user_len = np.diff(x.indptr).astype(np.float32)
    avg_len = float(np.mean(user_len)) if n_users > 0 else 1.0
    avg_len = max(avg_len, 1e-8)

    # Cập nhật trọng số cho từng interaction trong ma trận.
    for u in range(n_users):
        start = x.indptr[u]
        end = x.indptr[u + 1]
        if start == end:
            continue
        cols = x.indices[start:end]
        # tf là giá trị interaction hiện tại. Với implicit feedback thường là 1,
        # nhưng code vẫn tổng quát cho trường hợp có trọng số khác.
        tf = x.data[start:end]
        # norm phạt user có quá nhiều interaction, điều khiển bởi bm25_b.
        norm = bm25_k1 * (1.0 - bm25_b + bm25_b * user_len[u] / avg_len)
        denom = tf + norm
        denom[denom == 0.0] = 1e-8
        # Công thức BM25: idf * tf đã bão hòa / độ dài user đã chuẩn hóa.
        x.data[start:end] = idf[cols] * (tf * (bm25_k1 + 1.0)) / denom

    return x


def _adjust_user_center(x: sp.csr_matrix) -> sp.csr_matrix:
    """Adjusted-cosine: trừ đi trung bình khác không của mỗi người dùng khỏi các mục đã tương tác.
    
    Hàm này chuẩn hóa theo từng user.
    Nếu một user có xu hướng tương tác rất nhiều hoặc điểm rất cao với mọi item,
    ta trừ đi trung bình của user đó để giảm bias cá nhân.
    Adjusted cosine trừ đi trung bình của từng user.
    Mục đích: giảm bias do có user tương tác rất "mạnh" hoặc rất "yếu" với tất cả item.
    """
    x = x.tocsr(copy=True)
    for u in range(x.shape[0]):
        start = x.indptr[u]
        end = x.indptr[u + 1]
        if start == end:
            continue
        row_vals = x.data[start:end]
        row_mean = row_vals.mean()
        # Chỉ trừ mean trên các giá trị khác 0, vì ma trận sparse không lưu các item user chưa xem.
        x.data[start:end] = row_vals - row_mean
    # Sau khi trừ mean, có thể có giá trị bằng 0; xóa để ma trận gọn hơn.
    x.eliminate_zeros()
    return x


def train(
    interactions: sp.csr_matrix,
    neighbor_k: int = 100,
    shrink: float = 10.0,
    similarity: str = "cosine",
    use_iuf: bool = False,
    significance_beta: float = 0.0,
    bm25_k1: float = 1.2,
    bm25_b: float = 0.75,
) -> ItemCFModel:
    """Xây dựng độ tương đồng mục-mục từ ma trận người dùng-mục.

    Các chế độ tương đồng được hỗ trợ:
    - cosine: cosine tiêu chuẩn trên ma trận ẩn có trọng số.
    - adjusted_cosine: loại bỏ định kiến cấp người dùng bằng cách căn giữa mỗi hàng người dùng.
    - jaccard: trùng lặp / hợp nhị phân trên các mục đã tương tác.
    - bm25_cosine: tính lại trọng số kiểu BM25 sau đó tính cosine.

    Các tùy chọn chuẩn hóa bổ sung:
    - use_iuf: phạt các mục quá phổ biến thông qua tần suất người dùng nghịch đảo.
    - significance_beta: trọng số ý nghĩa sim *= co_count/(co_count+beta).
    """
    # Đây là hàm train chính.
    # Nói dễ hiểu: từ lịch sử user đã xem gì, hàm này tạo ra bảng "video nào giống video nào".
    #
    # Input:
    # - interactions: ma trận user-item.
    #
    # Output:
    # - train_matrix: ma trận gốc đã xử lý.
    # - similarity: ma trận item-item, dùng để gợi ý.
    # - item_popularity: độ phổ biến của từng item.
    # Đảm bảo input là CSR matrix vì code bên dưới truy cập theo hàng rất nhiều.
    if not sp.isspmatrix_csr(interactions):
        interactions = interactions.tocsr()

    # Dùng float32 để tiết kiệm bộ nhớ và đủ nhanh/chính xác cho recommender.
    x = interactions.astype(np.float32, copy=True)
    # Xóa các giá trị 0 đang được lưu thừa trong sparse matrix.
    x.eliminate_zeros()

    # Chuẩn hóa tên mode similarity để người dùng nhập "Cosine" hay " cosine " vẫn được.
    sim_mode = similarity.strip().lower()
    if sim_mode not in {"cosine", "adjusted_cosine", "jaccard", "bm25_cosine"}:
        raise ValueError(f"Unsupported similarity mode: {similarity}")

    # x_work là bản sẽ được biến đổi để tính similarity.
    # x gốc vẫn được giữ lại làm train_matrix và tính item_popularity.
    x_work = x
    if use_iuf:
        x_work = _apply_iuf(x_work)

    # Tùy mode, tiền xử lý ma trận trước khi tính item-item similarity.
    if sim_mode == "adjusted_cosine":
        x_work = _adjust_user_center(x_work)
    elif sim_mode == "bm25_cosine":
        x_work = _bm25_weight(x_work, bm25_k1=bm25_k1, bm25_b=bm25_b)

    # Jaccard dùng tập user đã tương tác với item.
    # similarity = số user cùng xem cả 2 item / số user xem ít nhất 1 trong 2 item.
    if sim_mode == "jaccard":
        # Nhánh này dùng Jaccard similarity.
        # Cách hiểu:
        # - A = tập user đã xem item A
        # - B = tập user đã xem item B
        # - Jaccard = số user xem cả A và B / số user xem A hoặc B
        # Đưa mỗi interaction về 1 để chỉ quan tâm có/không, không quan tâm giá trị lớn nhỏ.
        b = x.copy()
        b.data = np.ones_like(b.data, dtype=np.float32)
        # b.T @ b tạo ma trận item-item:
        # co_counts[i, j] = số user cùng tương tác item i và item j.
        co_counts = (b.T @ b).tocsr().astype(np.float32)
        # Đường chéo i,i là item với chính nó, không cần recommend nên set về 0.
        co_counts = co_counts.tolil()
        co_counts.setdiag(0.0)
        co_counts = co_counts.tocsr()
        co_counts.eliminate_zeros()

        # item_deg[j] = số user đã tương tác với item j.
        item_deg = np.asarray(b.sum(axis=0)).ravel().astype(np.float32)

        # Bắt đầu từ co_counts rồi biến từng giá trị thành Jaccard similarity.
        sim = co_counts.copy().astype(np.float32)
        for row in range(sim.shape[0]):
            start = sim.indptr[row]
            end = sim.indptr[row + 1]
            if start == end:
                continue
            cols = sim.indices[start:end]
            # inter = |users(item row) giao users(item col)|
            inter = sim.data[start:end]
            # union = |A hợp B| = |A| + |B| - |A giao B|
            union = item_deg[row] + item_deg[cols] - inter
            union[union == 0.0] = 1e-8
            # shrink được cộng vào mẫu số để làm similarity bớt cao khi dữ liệu quá ít.
            sim.data[start:end] = inter / (union + shrink)

        sim = _apply_significance_weight(sim, co_counts, significance_beta)

        # Chỉ giữ neighbor_k item giống nhất cho mỗi item.
        sim = _row_topk(sim, topk=neighbor_k)
        sim.eliminate_zeros()
        # Popularity = số user đã xem/tác động vào mỗi item.
        item_popularity = np.bincount(x.indices, minlength=x.shape[1]).astype(np.float32)
        return ItemCFModel(train_matrix=x, similarity=sim, item_popularity=item_popularity)

    # Các mode cosine cần norm của từng cột item.
    # Với cosine, mỗi item được xem như một vector user:
    # - item A: user nào đã xem A
    # - item B: user nào đã xem B
    # Nếu 2 vector có hướng giống nhau, nghĩa là 2 item có nhóm người xem giống nhau.
    # norm[item] = độ dài vector interaction của item đó.
    item_norms = np.sqrt(x_work.power(2).sum(axis=0)).A1.astype(np.float32)
    # Tránh chia cho 0 với item không có interaction.
    item_norms[item_norms == 0.0] = 1e-8

    # x_work.T @ x_work tính dot product giữa mọi cặp item.
    # Đây là phần tử số của cosine similarity.
    sim = (x_work.T @ x_work).tocsr().astype(np.float32)
    # Xóa đường chéo để item không được coi là hàng xóm của chính nó.
    sim = sim.tolil()
    sim.setdiag(0.0)
    sim = sim.tocsr()
    sim.eliminate_zeros()

    # Nếu dùng significance weighting, cần ma trận co_counts riêng.
    # co_counts tính trên bản binary của x gốc, không phụ thuộc BM25/IUF.
    co_counts = None
    if significance_beta > 0.0:
        b = x.copy()
        b.data = np.ones_like(b.data, dtype=np.float32)
        co_counts = (b.T @ b).tocsr().astype(np.float32)
        co_counts = co_counts.tolil()
        co_counts.setdiag(0.0)
        co_counts = co_counts.tocsr()
        co_counts.eliminate_zeros()

    for row in range(sim.shape[0]):
        start = sim.indptr[row]
        end = sim.indptr[row + 1]
        if start == end:
            continue
        cols = sim.indices[start:end]
        # Cosine similarity = dot(item_i, item_j) / (norm_i * norm_j).
        # shrink cộng vào mẫu số để giảm điểm với cặp item có ít bằng chứng.
        denom = item_norms[row] * item_norms[cols] + shrink
        sim.data[start:end] /= denom

    # Nếu co_counts đã được tính, tiếp tục phạt các similarity kém tin cậy.
    if co_counts is not None:
        sim = _apply_significance_weight(sim, co_counts, significance_beta)

    # Làm gọn ma trận similarity: mỗi item chỉ giữ neighbor_k hàng xóm mạnh nhất.
    sim = _row_topk(sim, topk=neighbor_k)
    sim.eliminate_zeros()

    # Độ phổ biến của item dùng khi predict để tùy chọn phạt item quá phổ biến.
    item_popularity = np.bincount(x.indices, minlength=x.shape[1]).astype(np.float32)
    return ItemCFModel(train_matrix=x, similarity=sim, item_popularity=item_popularity)


def predict(
    model: ItemCFModel,
    interactions: sp.csr_matrix | None = None,
    user_ids=None,
    k: int = 10,
    popularity_penalty_gamma: float = 0.0,
):
    """Tạo gợi ý top-k mục cho mỗi người dùng.
    
    Đây là hàm dự đoán/gợi ý.
    Sau khi train đã có bảng item giống item, hàm này làm:
    1. Nhìn các item user đã xem.
    2. Cộng điểm các item giống với chúng.
    3. Xóa các item user đã xem rồi.
    4. Lấy k item điểm cao nhất.
    Nếu không truyền interactions mới, predict trên chính ma trận train.
    Nếu có truyền interactions, dùng nó làm lịch sử hiện tại của user.
    """
    x = model.train_matrix if interactions is None else interactions.tocsr()
    sim = model.similarity
    item_popularity = model.item_popularity

    # Nếu không chỉ định user nào, tạo recommendation cho tất cả user trong ma trận.
    if user_ids is None:
        user_ids = np.arange(x.shape[0], dtype=np.int64)
    else:
        # Chuyển user_ids về numpy array để vòng lặp bên dưới ổn định.
        user_ids = np.asarray(list(user_ids), dtype=np.int64)

    # rec_rows sẽ chứa từng dòng kết quả: user_id, video_id, score, rank.
    rec_rows = []
    n_items = x.shape[1]

    for u in user_ids:
        # Ví dụ user u đã xem video A và B.
        # scores = điểm của mọi video khác dựa trên:
        # - video nào giống A
        # - video nào giống B
        # Video càng giống nhiều video user đã xem thì điểm càng cao.
        # Điểm recommend cho user u:
        # lấy các item user đã xem (x[u]) nhân với similarity item-item.
        # Item nào giống với nhiều item user đã xem sẽ có score cao.
        scores = (x[u] @ sim).toarray().ravel()

        # Tùy chọn phạt item phổ biến để kết quả bớt bị nghiêng về các video ai cũng xem.
        if popularity_penalty_gamma > 0.0:
            pop_penalty = np.power(np.log1p(item_popularity + 1.0), popularity_penalty_gamma)
            pop_penalty[pop_penalty == 0.0] = 1.0
            scores = scores / pop_penalty

        # Không recommend lại item user đã xem/tương tác.
        seen = x[u].indices
        if seen.size > 0:
            scores[seen] = -np.inf

        # Nếu tất cả score đều không hợp lệ thì bỏ qua user này.
        valid_mask = np.isfinite(scores)
        if not np.any(valid_mask):
            continue

        # Lấy nhanh k item có score cao nhất.
        # cand = min(k, n_items) để tránh k lớn hơn số item.
        cand = min(k, n_items)
        top_idx = np.argpartition(scores, -cand)[-cand:]
        # Sắp xếp các item top theo score giảm dần để gán rank 1,2,3...
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        rank = 1
        for item_idx in top_idx:
            score = float(scores[item_idx])
            if not np.isfinite(score):
                continue
            # Mỗi recommendation là 1 dòng trong DataFrame kết quả.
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

    # Trả về bảng kết quả để các script evaluation/submission xử lý tiếp.
    return pd.DataFrame(rec_rows, columns=["user_id", "video_id", "score", "rank"])
