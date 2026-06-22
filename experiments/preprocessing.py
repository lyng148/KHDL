"""
Tạo các artifact huấn luyện cho hệ thống gợi ý sử dụng
phương pháp chia thời gian leave-one-out (tách phần tử cuối theo thời gian).

Đầu ra:
    - Ma trận huấn luyện thưa (.npz)
    - Bản đồ ánh xạ người dùng (.json)
    - Bản đồ ánh xạ mục (.json)
    - Dữ liệu thực tế kiểm tra (Test ground truth) (.json)

Giả định:
    - Thiết lập phản hồi ẩn (implicit feedback setting).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import csr_matrix

# Thư mục này chứa pipeline tiền xử lý để xây dựng các artifacts
# cho hệ gợi ý (ma trận train thưa, ánh xạ user/item, ground truth).
# Các chú thích tiếng Việt bên dưới giải thích từng bước chính.


# ---------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------

RAW_PATH_1 = Path("../data/raw/log_standard_4_08_to_4_21_pure.csv")
RAW_PATH_2 = Path("../data/raw/log_standard_4_22_to_5_08_pure.csv")
OUTPUT_DIR = Path("../data/processed")

MIN_USER_INTERACTIONS = 4
MIN_ITEM_INTERACTIONS = 5
POS_THRESHOLD_MS = 3000


# ---------------------------------------------------------------------
# Các hàm cốt lõi
# ---------------------------------------------------------------------

def load_data(path1: Path, path2: Path) -> pd.DataFrame:
    """
    Tải và nối các dữ liệu tương tác thô.

    Tham số
    ----------
    path1 : Path
    path2 : Path

    Trả về
    -------
    pd.DataFrame
    """
    # Hàm này đọc hai file CSV thô và nối chúng lại thành một DataFrame duy nhất.
    # Kiểm tra các cột cần thiết và raise lỗi nếu thiếu.
    df1 = pd.read_csv(path1)
    df2 = pd.read_csv(path2)
    df = pd.concat([df1, df2], ignore_index=True)

    required_cols = {"user_id", "video_id", "play_time_ms", "time_ms"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def filter_sparse_entities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Loại bỏ người dùng và mục thưa (ít tương tác).

    Trả về
    -------
    pd.DataFrame
    """
    # Lọc bỏ các video và user có quá ít tương tác.
    # Mục đích: loại những thực thể quá hiếm để tránh nhiễu khi huấn luyện.
    df = df.groupby("video_id").filter(lambda x: len(x) >= MIN_ITEM_INTERACTIONS)
    df = df.groupby("user_id").filter(lambda x: len(x) >= MIN_USER_INTERACTIONS)

    return df


def compute_interaction_signal(df: pd.DataFrame) -> pd.DataFrame:
    """
    Biến đổi thời gian phát thô thành điểm tương tác phản hồi ẩn.

    Hàm này chuyển đổi `play_time_ms` thành tín hiệu ẩn có trọng số
    phù hợp với các mô hình lọc cộng tác.

    Logic biến đổi
    --------------------
    - Nếu play_time_ms == 0:
        Điểm tương tác = 0.0
        Điều này thể hiện tương tác tiêu cực rõ ràng / bỏ qua.
        Chúng tôi không áp dụng biến đổi log cho các giá trị bằng không để giữ nguyên
        việc thực sự không có sự tham gia.

    - Nếu play_time_ms > 0:
        Điểm tương tác = log(1 + play_time_ms)

    Trả về
    -------
    pd.DataFrame
        Bản sao của dataframe đầu vào với một cột bổ sung:
        `interaction` (float32)
    """
    df = df.copy()

    play_time = df["play_time_ms"].astype(float)
    # Chúng ta chuyển thời gian xem thành điểm tương tác implicit bằng log(1 + ms).
    # Các giá trị 0 giữ nguyên để biểu diễn không có tương tác.
    interaction = np.where(play_time == 0.0, 0.0, np.log1p(play_time))

    df["interaction"] = interaction.astype(np.float32)

    return df


def temporal_leave_one_out(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Thực hiện phân tách leave-one-out cho mỗi người dùng theo thời gian.

    Trả về
    -------
    train_df : pd.DataFrame
    test_df : pd.DataFrame
    """
    df = df.sort_values("time_ms")

    train_parts = []
    test_parts = []

    for _, group in df.groupby("user_id"):
        group = group.sort_values("time_ms")

        # Với mỗi user: giữ tương tác cuối cùng làm test, các tương tác trước đó làm train.
        # Nếu user chỉ có 1 tương tác (đã bị lọc trước đó), group.iloc[:-1] sẽ là empty.
        train_parts.append(group.iloc[:-1])
        test_parts.append(group.iloc[-1:])

    train_df = pd.concat(train_parts).reset_index(drop=True)
    test_df = pd.concat(test_parts).reset_index(drop=True)

    return train_df, test_df


def build_mappings(
    train_df: pd.DataFrame,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Tạo ánh xạ chỉ mục người dùng và mục từ duy nhất dữ liệu huấn luyện.

    Trả về
    -------
    user_map : Dict[int, int]
    item_map : Dict[int, int]
    """
    user_ids = train_df["user_id"].astype(int).unique()
    item_ids = train_df["video_id"].astype(int).unique()

    # Tạo ánh xạ từ ID gốc sang chỉ số liên tiếp (0..N-1)
    # Lưu ý: chỉ dùng IDs có trong train_df để tránh leak thông tin từ test.
    user_map = {int(u): int(i) for i, u in enumerate(user_ids)}
    item_map = {int(v): int(i) for i, v in enumerate(item_ids)}

    return user_map, item_map


def build_sparse_matrix(
    train_df: pd.DataFrame,
    user_map: Dict[int, int],
    item_map: Dict[int, int],
) -> csr_matrix:
    """
    Xây dựng ma trận tương tác người dùng-mục CSR.

    CSR được sử dụng vì các tập dữ liệu gợi ý cực kỳ thưa thớt
    (hầu hết người dùng chỉ tương tác với một phần nhỏ các mục).

    Việc lưu trữ dữ liệu dưới dạng DataFrame hoặc CSV dày đặc sẽ lãng phí bộ nhớ
    bằng cách lưu trữ hầu hết các số không. Thay vào đó, CSR chỉ lưu trữ các
    tương tác phi không và hỗ trợ các thao tác phân tích nhân tử ma trận nhanh chóng.

    Trả về
    -------
    csr_matrix
    """
    rows = train_df["user_id"].map(user_map).values
    cols = train_df["video_id"].map(item_map).values
    data = train_df["interaction"].values

    # Chú ý: rows/cols phải cùng chiều với data; các giá trị NaN (nếu có) nên được xử lý trước.
    n_users = len(user_map)
    n_items = len(item_map)

    matrix = csr_matrix(
        (data, (rows, cols)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )

    return matrix


def build_test_ground_truth(
    test_df: pd.DataFrame,
    user_map: Dict[int, int],
    item_map: Dict[int, int],
) -> Dict[int, int]:
    """
    Xây dựng từ điển dữ liệu thực tế (ground truth) để đánh giá bộ gợi ý.

    Dữ liệu thực tế đại diện cho tương tác thực tế trong tương lai mà mô hình
    nên xếp hạng cao trong quá trình đánh giá. Chúng tôi lọc tương tác thực tế
    dưới dạng play_time_ms >= một ngưỡng nào đó.

    Vì chúng tôi sử dụng chia tách thời gian leave-one-out, mỗi người dùng có
    chính xác một tương tác kiểm tra (tương tác gần đây nhất). Do đó,
    dữ liệu thực tế được lưu trữ dưới dạng:

        { chỉ_mục_người_dùng : chỉ_mục_mục }

    Cấu trúc này được sử dụng để đánh giá các chỉ số xếp hạng như
    Recall@K và NDCG@K bằng cách kiểm tra xem mô hình có thể khôi phục
    tương tác bị giữ lại hay không.

    Trả về
    -------
    Dict[chỉ_mục_người_dùng, chỉ_mục_mục]
    """
    test_df = test_df.copy()

    # Xác định interaction 'positive' trong tập test bằng ngưỡng thời gian xem.
    # Nếu play_time_ms >= POS_THRESHOLD_MS thì xem là tương tác hợp lệ để đánh giá.
    test_df["relevant"] = (
        test_df["play_time_ms"] >= POS_THRESHOLD_MS
    ).astype(int)

    gt = {}

    for _, row in test_df.iterrows():
        if row["relevant"] == 1:
            user_id = int(row["user_id"])
            video_id = int(row["video_id"])

            if user_id in user_map and video_id in item_map:
                gt[user_map[user_id]] = item_map[video_id]

    return gt


def save_artifacts(
    train_matrix: csr_matrix,
    user_map: Dict[int, int],
    item_map: Dict[int, int],
    test_ground_truth: Dict[int, int],
) -> None:
    """
    Lưu trữ lâu dài các artifact vào đĩa.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Lưu ma trận train ở định dạng .npz (sparse) để tiết kiệm bộ nhớ.
    sp.save_npz(OUTPUT_DIR / "train_matrix.npz", train_matrix)

    with open(OUTPUT_DIR / "user_map.json", "w") as f:
        json.dump(user_map, f)

    with open(OUTPUT_DIR / "item_map.json", "w") as f:
        json.dump(item_map, f)

    with open(OUTPUT_DIR / "test_ground_truth.json", "w") as f:
        json.dump(test_ground_truth, f)


# ---------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------

def main() -> None:
    """
    Thực thi toàn bộ đường ống chuẩn bị dữ liệu.
    """
    # 1) Load dữ liệu thô
    df = load_data(RAW_PATH_1, RAW_PATH_2)
    # 2) Lọc các thực thể thưa
    df = filter_sparse_entities(df)
    df = compute_interaction_signal(df)

    # 3) Chia temporal leave-one-out (mỗi user 1 test cuối cùng)
    train_df, test_df = temporal_leave_one_out(df)

    # 4) Tạo ánh xạ user/item chỉ từ dữ liệu train
    user_map, item_map = build_mappings(train_df)

    # 5) Xây dựng ma trận thưa CSR cho huấn luyện
    train_matrix = build_sparse_matrix(train_df, user_map, item_map)

    # 6) Tạo ground truth cho đánh giá
    test_ground_truth = build_test_ground_truth(
        test_df,
        user_map,
        item_map,
    )

    # 7) Lưu artifacts ra đĩa
    save_artifacts(
        train_matrix,
        user_map,
        item_map,
        test_ground_truth,
    )

    print("Dataset successfully built.")
    print(f"Users: {len(user_map)}")
    print(f"Items: {len(item_map)}")
    print(f"Ground truth users: {len(test_ground_truth)}")


if __name__ == "__main__":
    main()