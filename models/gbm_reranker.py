"""Bộ tái xếp hạng gradient boosting cho gợi ý hai giai đoạn.

Module này định nghĩa một mô hình dựa trên cây đơn giản để xếp hạng lại các mục
ứng cử viên được tạo bởi mô hình lọc cộng tác giai đoạn một (ví dụ:
ALS hoặc ItemCF).

Mẫu sử dụng điển hình là:
    - Xây dựng một tập ứng cử viên cho mỗi người dùng từ ALS/ItemCF.
    - Xây dựng một bảng đặc trưng với một hàng cho mỗi ứng cử viên (user, item).
    - Huấn luyện GBMRerankerModel trên các đặc trưng này bằng cách sử dụng một nhãn
      nhị phân cho biết ứng cử viên có phải là dữ liệu thực tế (ground truth) bị giữ lại hay không.
    - Sử dụng điểm số của mô hình đã huấn luyện để xếp hạng lại các ứng cử viên cho từng người dùng.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier


@dataclass
class GBMRerankerModel:
    """Bộ chứa cho bộ tái xếp hạng gradient boosting đã huấn luyện."""

    gbm: GradientBoostingClassifier
    feature_columns: list[str]


def train_reranker(
    train_df: pd.DataFrame,
    feature_columns: Sequence[str],
    label_column: str = "label",
    random_state: int | None = 42,
) -> GBMRerankerModel:
    """Huấn luyện bộ tái xếp hạng gradient boosting trên các đặc trưng ứng cử viên.

    Tham số
    ----------
    train_df:
        DataFrame chứa các hàng ứng cử viên và đặc trưng.
    feature_columns:
        Tên của các cột đặc trưng số được sử dụng làm đầu vào mô hình.
    label_column:
        Tên của cột nhãn nhị phân (1 = mục dữ liệu thực tế).
    random_state:
        Seed cho khả năng tái lập.
    """
    x = train_df[list(feature_columns)].to_numpy(dtype=np.float32, copy=False)
    y = train_df[label_column].to_numpy(dtype=np.int32, copy=False)

    gbm = GradientBoostingClassifier(random_state=random_state)
    gbm.fit(x, y)

    return GBMRerankerModel(gbm=gbm, feature_columns=list(feature_columns))


def score_candidates(
    model: GBMRerankerModel,
    candidates_df: pd.DataFrame,
) -> np.ndarray:
    """Trả về điểm số xếp hạng lại cho các hàng ứng cử viên.

    Đầu ra là xác suất dự đoán của nhãn=1 (tương tác tích cực).
    """
    x = candidates_df[model.feature_columns].to_numpy(dtype=np.float32, copy=False)
    proba = model.gbm.predict_proba(x)
    # Cột 1 tương ứng với lớp tương tác tích cực.
    return proba[:, 1]
