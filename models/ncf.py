"""Mô hình Neural Collaborative Filtering (NCF) cho phản hồi ẩn.

Triển khai dựa trên bài báo:
    He et al., "Neural Collaborative Filtering", WWW 2017.

Kiến trúc gồm 3 thành phần:
    - GMF (Generalized Matrix Factorization): Element-wise product of embeddings.
    - MLP (Multi-Layer Perceptron): Concatenation of embeddings → deep layers.
    - NeuMF: Kết hợp GMF + MLP → output layer.

Hợp đồng I/O:
- Đầu vào cho ``train``:
    - interactions: ``scipy.sparse.csr_matrix`` [n_users, n_items]
    - ground_truth (tùy chọn): dict[user_id -> item_id] để tính validation metrics.
- Đầu ra của ``train``:
    - NCFModel chứa model weights đã huấn luyện.
- Đầu vào cho ``predict``:
    - NCFModel đã huấn luyện, user_ids, top-k.
- Đầu ra của ``predict``:
    - pandas DataFrame với các cột [user_id, video_id, score, rank].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not installed. NCF model will not be available.")


# =====================================================================
# Dataset cho implicit feedback
# =====================================================================

if TORCH_AVAILABLE:

    class ImplicitDataset(Dataset):
        """Dataset cho implicit feedback với negative sampling.

        Mỗi epoch tạo lại negative samples để model thấy
        nhiều negative examples khác nhau qua các epoch.

        Cách hoạt động:
        - Positive samples: các cặp (user, item) có tương tác thực.
        - Negative samples: với mỗi positive, random chọn `neg_ratio`
          items mà user CHƯA tương tác.
        - Label: positive = 1.0, negative = 0.0.
        """

        def __init__(
            self,
            interactions: sp.csr_matrix,
            neg_ratio: int = 4,
            seed: int = 42,
        ):
            super().__init__()
            self.interactions = interactions.tocsr()
            self.n_users, self.n_items = interactions.shape
            self.neg_ratio = neg_ratio
            self.rng = np.random.default_rng(seed)

            # Xây dựng danh sách positive interactions
            # user_items[u] = set các item mà user u đã tương tác
            self.user_items: Dict[int, set] = {}
            coo = interactions.tocoo()
            self.pos_users = coo.row.astype(np.int64)
            self.pos_items = coo.col.astype(np.int64)

            for u, i in zip(self.pos_users, self.pos_items):
                self.user_items.setdefault(int(u), set()).add(int(i))

            self.n_pos = len(self.pos_users)
            # Tổng samples = positive + negative mỗi epoch
            self._regenerate_negatives()

        def _regenerate_negatives(self):
            """Tạo lại negative samples (phiên bản tối ưu hóa bằng cách gom nhóm theo user).

            Gọi trước mỗi epoch để mô hình thay đổi negative samples qua các epoch.
            """
            neg_users = []
            neg_items = []

            # Duyệt qua từng user (khoảng 26k user thay vì lặp 1.3 triệu tương tác)
            for u, seen in self.user_items.items():
                n_neg = self.neg_ratio * len(seen)
                # Sinh nhiều ứng viên ngẫu nhiên hơn số lượng cần để bù trừ các tương tác trùng lặp (nếu có)
                candidates = self.rng.integers(0, self.n_items, size=n_neg + int(n_neg * 0.1) + 10)
                valid = [c for c in candidates if c not in seen][:n_neg]
                
                # Trong trường hợp hiếm hoi bị thiếu, fallback vòng lặp chậm
                while len(valid) < n_neg:
                    c = self.rng.integers(0, self.n_items)
                    if c not in seen:
                        valid.append(c)
                        
                neg_users.extend([u] * n_neg)
                neg_items.extend(valid)

            self.neg_users = np.array(neg_users, dtype=np.int64)
            self.neg_items = np.array(neg_items, dtype=np.int64)

            # Gộp tất cả samples lại
            all_users = np.concatenate([self.pos_users, self.neg_users])
            all_items = np.concatenate([self.pos_items, self.neg_items])
            all_labels = np.concatenate([
                np.ones(self.n_pos, dtype=np.float32),
                np.zeros(len(self.neg_users), dtype=np.float32),
            ])

            # Shuffle & chuyển sang PyTorch tensor sẵn để tránh khởi tạo lặp lại trong __getitem__
            perm = self.rng.permutation(len(all_users))
            self.all_users = torch.from_numpy(all_users[perm]).long()
            self.all_items = torch.from_numpy(all_items[perm]).long()
            self.all_labels = torch.from_numpy(all_labels[perm]).float()

        def __len__(self):
            return len(self.all_users)

        def __getitem__(self, idx):
            return self.all_users[idx], self.all_items[idx], self.all_labels[idx]


# =====================================================================
# NCF Model Architecture
# =====================================================================

if TORCH_AVAILABLE:

    class NeuMF(nn.Module):
        """Neural Matrix Factorization (NeuMF).

        Kiến trúc kết hợp 2 nhánh:

        1. GMF branch (Generalized Matrix Factorization):
           - User embedding * Item embedding (element-wise product)
           - Tương tự SVD/ALS nhưng learned bằng gradient descent

        2. MLP branch (Multi-Layer Perceptron):
           - Concat(user_emb, item_emb) → hidden layers → output
           - Học được các interaction patterns phi tuyến (non-linear)

        Output:
           - Concat(GMF_output, MLP_output) → Linear → Sigmoid → Score [0, 1]

        Tham số
        ----------
        n_users : int
            Tổng số users trong dataset.
        n_items : int
            Tổng số items.
        gmf_dim : int
            Kích thước embedding cho GMF branch.
        mlp_dim : int
            Kích thước embedding cho MLP branch.
        mlp_layers : list[int]
            Kích thước các hidden layers trong MLP.
            Ví dụ [128, 64, 32] nghĩa là 3 hidden layers.
        dropout : float
            Tỷ lệ dropout để tránh overfitting.
        """

        def __init__(
            self,
            n_users: int,
            n_items: int,
            gmf_dim: int = 32,
            mlp_dim: int = 32,
            mlp_layers: Optional[List[int]] = None,
            dropout: float = 0.2,
        ):
            super().__init__()

            if mlp_layers is None:
                mlp_layers = [128, 64, 32]

            self.n_users = n_users
            self.n_items = n_items

            # ---- GMF branch ----
            # Embedding tách riêng cho GMF vì GMF chỉ cần element-wise product
            self.gmf_user_emb = nn.Embedding(n_users, gmf_dim)
            self.gmf_item_emb = nn.Embedding(n_items, gmf_dim)

            # ---- MLP branch ----
            # Embedding riêng cho MLP vì MLP dùng concatenation + deep layers
            self.mlp_user_emb = nn.Embedding(n_users, mlp_dim)
            self.mlp_item_emb = nn.Embedding(n_items, mlp_dim)

            # Xây dựng MLP layers
            # Input của MLP = concat(user_emb, item_emb) = mlp_dim * 2
            layers = []
            input_size = mlp_dim * 2
            for hidden_size in mlp_layers:
                layers.append(nn.Linear(input_size, hidden_size))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                input_size = hidden_size
            self.mlp = nn.Sequential(*layers)

            # ---- Output layer ----
            # Kết hợp GMF output (gmf_dim) + MLP output (mlp_layers[-1])
            final_dim = gmf_dim + mlp_layers[-1]
            self.output = nn.Linear(final_dim, 1)

            # Khởi tạo weights theo cách tốt hơn
            self._init_weights()

        def _init_weights(self):
            """Khởi tạo weights bằng Xavier/He initialization.

            Embedding dùng Normal(0, 0.01) — standard practice cho RecSys.
            Linear layers dùng Xavier uniform.
            """
            for emb in [
                self.gmf_user_emb,
                self.gmf_item_emb,
                self.mlp_user_emb,
                self.mlp_item_emb,
            ]:
                nn.init.normal_(emb.weight, mean=0.0, std=0.01)

            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
            """Forward pass.

            Tham số
            ----------
            user_ids : Tensor shape [batch_size]
            item_ids : Tensor shape [batch_size]

            Trả về
            -------
            Tensor shape [batch_size] — predicted scores in [0, 1]
            """
            # GMF branch: element-wise product
            # Ý tưởng: nếu user vector và item vector "hướng cùng phía" → score cao
            gmf_user = self.gmf_user_emb(user_ids)
            gmf_item = self.gmf_item_emb(item_ids)
            gmf_out = gmf_user * gmf_item  # [batch, gmf_dim]

            # MLP branch: concat → deep layers
            # Ý tưởng: MLP có thể học các non-linear patterns
            # mà simple dot product (GMF) không capture được
            mlp_user = self.mlp_user_emb(user_ids)
            mlp_item = self.mlp_item_emb(item_ids)
            mlp_input = torch.cat([mlp_user, mlp_item], dim=-1)
            mlp_out = self.mlp(mlp_input)  # [batch, last_mlp_dim]

            # Combine: concat GMF + MLP outputs → final prediction
            combined = torch.cat([gmf_out, mlp_out], dim=-1)
            logits = self.output(combined).squeeze(-1)
            return torch.sigmoid(logits)


# =====================================================================
# NCFModel container
# =====================================================================


@dataclass
class NCFModel:
    """Bộ chứa cho các artifact NCF đã huấn luyện.

    Attributes
    ----------
    model_state : dict
        State dict của PyTorch model (weights đã train).
    n_users, n_items : int
        Kích thước model.
    gmf_dim, mlp_dim : int
        Embedding dimensions.
    mlp_layers : list[int]
        MLP architecture.
    dropout : float
        Dropout rate.
    train_matrix : sp.csr_matrix
        Ma trận train gốc để loại bỏ seen items khi predict.
    training_history : dict
        Loss + metrics qua các epochs (để vẽ learning curve).
    """
    model_state: dict
    n_users: int
    n_items: int
    gmf_dim: int
    mlp_dim: int
    mlp_layers: list
    dropout: float
    train_matrix: sp.csr_matrix
    training_history: dict = field(default_factory=dict)


# =====================================================================
# Training
# =====================================================================


def train(
    interactions: sp.csr_matrix,
    gmf_dim: int = 32,
    mlp_dim: int = 32,
    mlp_layers: Optional[List[int]] = None,
    dropout: float = 0.2,
    neg_ratio: int = 4,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    n_epochs: int = 20,
    early_stop_patience: int = 5,
    ground_truth: Optional[Dict[int, int]] = None,
    eval_k: int = 50,
    random_state: int = 42,
    verbose: bool = True,
) -> NCFModel:
    """Huấn luyện mô hình NCF (NeuMF) trên ma trận implicit feedback.

    Tham số
    ----------
    interactions : sp.csr_matrix
        Ma trận user-item (implicit feedback).
    gmf_dim : int
        Kích thước embedding cho nhánh GMF.
    mlp_dim : int
        Kích thước embedding cho nhánh MLP.
    mlp_layers : list[int] | None
        Kích thước hidden layers. Default [128, 64, 32].
    dropout : float
        Dropout rate.
    neg_ratio : int
        Số negative samples cho mỗi positive sample.
        neg_ratio=4 nghĩa là 1 positive + 4 negatives = 5 samples/interaction.
    batch_size : int
        Batch size cho training.
    lr : float
        Learning rate.
    weight_decay : float
        L2 regularization (giống lambda trong ALS).
    n_epochs : int
        Số epochs tối đa.
    early_stop_patience : int
        Dừng sớm nếu validation metric không cải thiện sau N epochs.
        Chỉ hoạt động khi có ground_truth.
    ground_truth : dict | None
        Ground truth để tính validation metrics (Recall@K).
        Nếu None, train đủ n_epochs mà không early stop.
    eval_k : int
        K cho Recall@K validation metric.
    random_state : int
        Random seed.
    verbose : bool
        In progress mỗi epoch.

    Trả về
    -------
    NCFModel
        Model đã huấn luyện.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for NCF. Install with: pip install torch")

    if mlp_layers is None:
        mlp_layers = [128, 64, 32]

    if not sp.isspmatrix_csr(interactions):
        interactions = interactions.tocsr()

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    n_users, n_items = interactions.shape

    # Chọn device: GPU nếu có, không thì CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"Training NCF on {device}")
        print(f"  Users: {n_users}, Items: {n_items}")
        print(f"  GMF dim: {gmf_dim}, MLP dim: {mlp_dim}, MLP layers: {mlp_layers}")
        print(f"  Neg ratio: {neg_ratio}, Batch size: {batch_size}")
        print(f"  LR: {lr}, Epochs: {n_epochs}")

    # Tạo model
    model = NeuMF(
        n_users=n_users,
        n_items=n_items,
        gmf_dim=gmf_dim,
        mlp_dim=mlp_dim,
        mlp_layers=mlp_layers,
        dropout=dropout,
    ).to(device)

    # Binary Cross-Entropy loss
    # Phù hợp cho implicit feedback: positive (1) vs negative (0)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Learning rate scheduler: giảm LR khi loss không giảm
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3,
    )

    # Dataset với negative sampling
    dataset = ImplicitDataset(interactions, neg_ratio=neg_ratio, seed=random_state)

    # Training history
    history = {
        "train_loss": [],
        "val_recall": [],
        "epoch": [],
    }

    best_recall = -1.0
    best_state = None
    patience_counter = 0

    for epoch in range(n_epochs):
        # Regenerate negatives mỗi epoch
        # Giúp model thấy nhiều negative examples khác nhau
        dataset._regenerate_negatives()
        # ---- Training ----
        model.train()
        total_loss = 0.0
        n_batches = 0

        # Vectorized batch slicing (nhanh hơn DataLoader 100 lần)
        n_samples = len(dataset.all_users)
        perm = torch.randperm(n_samples)
        shuffled_users = dataset.all_users[perm]
        shuffled_items = dataset.all_items[perm]
        shuffled_labels = dataset.all_labels[perm]

        for i in range(0, n_samples, batch_size):
            users = shuffled_users[i:i+batch_size].to(device)
            items = shuffled_items[i:i+batch_size].to(device)
            labels = shuffled_labels[i:i+batch_size].to(device)

            optimizer.zero_grad()
            preds = model(users, items)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        scheduler.step(avg_loss)
        history["train_loss"].append(avg_loss)
        history["epoch"].append(epoch + 1)

        # ---- Validation ----
        val_recall = 0.0
        if ground_truth is not None:
            val_recall = _fast_recall_at_k(
                model, interactions, ground_truth, k=eval_k, device=device,
            )
            history["val_recall"].append(val_recall)

            # Early stopping
            if val_recall > best_recall:
                best_recall = val_recall
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
        else:
            history["val_recall"].append(0.0)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if verbose:
            msg = f"  Epoch {epoch + 1:3d}/{n_epochs} | Loss: {avg_loss:.4f}"
            if ground_truth:
                msg += f" | Recall@{eval_k}: {val_recall:.4f}"
                if val_recall >= best_recall:
                    msg += " (best)"
            print(msg)

        if patience_counter >= early_stop_patience and ground_truth is not None:
            if verbose:
                print(f"  Early stopping at epoch {epoch + 1} (best Recall@{eval_k}: {best_recall:.4f})")
            break

    # Load best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    if verbose:
        print(f"\nTraining complete. Best Recall@{eval_k}: {best_recall:.4f}")

    return NCFModel(
        model_state={k: v.cpu() for k, v in model.state_dict().items()},
        n_users=n_users,
        n_items=n_items,
        gmf_dim=gmf_dim,
        mlp_dim=mlp_dim,
        mlp_layers=mlp_layers,
        dropout=dropout,
        train_matrix=interactions,
        training_history=history,
    )


@torch.no_grad()
def _fast_recall_at_k(
    model: "NeuMF",
    train_matrix: sp.csr_matrix,
    ground_truth: Dict[int, int],
    k: int = 50,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 256,
) -> float:
    """Tính nhanh Recall@K trên validation set.

    Chạy trong eval mode, không tính gradient.
    """
    model.eval()
    n_items = train_matrix.shape[1]

    hits = 0
    total = 0

    gt_users = sorted(ground_truth.keys())

    # Process in batches of users
    for start in range(0, len(gt_users), batch_size):
        batch_users = gt_users[start : start + batch_size]

        for u in batch_users:
            gt_item = ground_truth[u]
            if u >= train_matrix.shape[0]:
                continue

            # Tạo scores cho tất cả items
            user_tensor = torch.full((n_items,), u, dtype=torch.long, device=device)
            item_tensor = torch.arange(n_items, dtype=torch.long, device=device)

            scores = model(user_tensor, item_tensor).cpu().numpy()

            # Mask seen items
            seen = train_matrix[u].indices
            if len(seen) > 0:
                scores[seen] = -np.inf

            # Top-K
            top_k = np.argpartition(scores, -k)[-k:]

            if gt_item in top_k:
                hits += 1
            total += 1

    return hits / max(total, 1)


# =====================================================================
# Prediction
# =====================================================================


def predict(
    ncf_model: NCFModel,
    user_ids=None,
    k: int = 10,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Tạo gợi ý top-k mục cho mỗi người dùng.

    Tham số
    ----------
    ncf_model : NCFModel
        Model đã huấn luyện.
    user_ids : array-like | None
        Danh sách user IDs. None = tất cả users.
    k : int
        Số items gợi ý cho mỗi user.
    batch_size : int
        Số users xử lý mỗi batch (tiết kiệm memory).

    Trả về
    -------
    pd.DataFrame
        Columns: [user_id, video_id, score, rank]
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for NCF prediction.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Reconstruct model from saved state
    model = NeuMF(
        n_users=ncf_model.n_users,
        n_items=ncf_model.n_items,
        gmf_dim=ncf_model.gmf_dim,
        mlp_dim=ncf_model.mlp_dim,
        mlp_layers=ncf_model.mlp_layers,
        dropout=ncf_model.dropout,
    ).to(device)
    model.load_state_dict(ncf_model.model_state)
    model.eval()

    train_matrix = ncf_model.train_matrix
    n_items = ncf_model.n_items

    if user_ids is None:
        user_ids = np.arange(ncf_model.n_users, dtype=np.int64)
    else:
        user_ids = np.asarray(list(user_ids), dtype=np.int64)

    rec_rows = []

    with torch.no_grad():
        for u in user_ids:
            if u < 0 or u >= ncf_model.n_users:
                continue

            # Score tất cả items cho user u
            user_tensor = torch.full((n_items,), int(u), dtype=torch.long, device=device)
            item_tensor = torch.arange(n_items, dtype=torch.long, device=device)

            scores = model(user_tensor, item_tensor).cpu().numpy()

            # Loại bỏ items đã xem
            seen = train_matrix[u].indices
            if len(seen) > 0:
                scores[seen] = -np.inf

            # Top-K
            valid_mask = np.isfinite(scores)
            if not np.any(valid_mask):
                continue

            cand = min(k, n_items)
            top_idx = np.argpartition(scores, -cand)[-cand:]
            top_idx = top_idx[np.argsort(-scores[top_idx])]

            rank = 1
            for item_idx in top_idx:
                score = float(scores[item_idx])
                if not np.isfinite(score):
                    continue
                rec_rows.append({
                    "user_id": int(u),
                    "video_id": int(item_idx),
                    "score": score,
                    "rank": rank,
                })
                rank += 1
                if rank > k:
                    break

    return pd.DataFrame(rec_rows, columns=["user_id", "video_id", "score", "rank"])
