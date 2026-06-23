# Slide: Thuật toán ItemCF trong `models/itemcf.py`

## Slide 1: Tiêu đề

**Item-Based Collaborative Filtering (ItemCF)**

Mục tiêu:

- Gợi ý video/item mới cho user.
- Dựa trên lịch sử tương tác của nhiều user.
- Không học "user giống user", mà học "item nào giống item nào".

---

## Slide 2: Ý tưởng chính

ItemCF trả lời câu hỏi:

**"Nếu user đã xem video A, thì nên gợi ý video nào giống A?"**

Ví dụ:

- Nhiều user xem video A cũng xem video B.
- Khi đó A và B được xem là giống nhau.
- Nếu một user đã xem A nhưng chưa xem B, model có thể gợi ý B.

---

## Slide 3: Dữ liệu đầu vào

Input chính là ma trận `interactions`.

Đây là ma trận user-item:

|        | Video 0 | Video 1 | Video 2 |
|--------|---------|---------|---------|
| User 0 | 1       | 0       | 1       |
| User 1 | 0       | 1       | 1       |
| User 2 | 1       | 1       | 0       |

Ý nghĩa:

- Hàng = user.
- Cột = video/item.
- Giá trị khác 0 = user đã tương tác với video đó.

Trong code, ma trận này dùng dạng `scipy.sparse.csr_matrix` để tiết kiệm bộ nhớ.

---

## Slide 4: Output của model

Sau khi train, hàm `train()` trả về `ItemCFModel`.

```python
@dataclass
class ItemCFModel:
    train_matrix: sp.csr_matrix
    similarity: sp.csr_matrix
    item_popularity: np.ndarray
```

Trong đó:

- `train_matrix`: ma trận user-item đã xử lý.
- `similarity`: ma trận item-item similarity.
- `item_popularity`: độ phổ biến của từng item.

Quan trọng nhất là `similarity`.

`similarity[i, j]` càng cao thì item `i` và item `j` càng giống nhau.

---

## Slide 5: Tổng quan luồng thuật toán

Thuật toán gồm 2 giai đoạn chính:

**Giai đoạn 1: Train**

1. Nhận ma trận user-item.
2. Tiền xử lý dữ liệu.
3. Tính độ giống nhau giữa các item.
4. Giữ lại top-k item giống nhất cho mỗi item.
5. Lưu model.

**Giai đoạn 2: Predict**

1. Lấy các item user đã xem.
2. Tìm các item giống với chúng.
3. Tính điểm recommendation.
4. Loại bỏ item user đã xem rồi.
5. Trả về top-k item có điểm cao nhất.

---

## Slide 6: Hàm `train()` làm gì?

Hàm `train()` là hàm học model.

```python
model = train(interactions=train_matrix)
```

Nói dễ hiểu:

Từ lịch sử user đã xem gì, hàm này tạo ra bảng:

**"Video nào giống video nào?"**

Ví dụ output có thể hiểu như:

| Item | Item giống nhất |
|------|-----------------|
| A    | B, C, D         |
| B    | A, E, F         |
| C    | A, D, G         |

---

## Slide 7: Các tham số quan trọng trong `train()`

```python
def train(
    interactions,
    neighbor_k=100,
    shrink=10.0,
    similarity="cosine",
    use_iuf=False,
    significance_beta=0.0,
    bm25_k1=1.2,
    bm25_b=0.75,
)
```

Ý nghĩa:

- `neighbor_k`: mỗi item giữ lại bao nhiêu item giống nhất.
- `shrink`: giảm độ tin cậy khi dữ liệu còn ít.
- `similarity`: cách tính item giống item.
- `use_iuf`: giảm ảnh hưởng của item quá phổ biến.
- `significance_beta`: phạt cặp item có ít user cùng xem.
- `bm25_k1`, `bm25_b`: tham số cho BM25.

---

## Slide 8: Bước 1 - Chuẩn hóa ma trận input

Trong `train()`:

```python
if not sp.isspmatrix_csr(interactions):
    interactions = interactions.tocsr()

x = interactions.astype(np.float32, copy=True)
x.eliminate_zeros()
```

Ý nghĩa:

- Chuyển ma trận về dạng CSR để truy cập theo hàng nhanh hơn.
- Dùng `float32` để tiết kiệm bộ nhớ.
- Xóa các giá trị 0 bị lưu thừa trong sparse matrix.

Sparse matrix cần thiết vì dữ liệu recommendation thường rất thưa:

- Rất nhiều user.
- Rất nhiều video.
- Mỗi user chỉ xem một phần nhỏ video.

---

## Slide 9: Bước 2 - Chọn cách tính similarity

Code hỗ trợ 4 kiểu similarity:

```python
{"cosine", "adjusted_cosine", "jaccard", "bm25_cosine"}
```

Ý nghĩa:

- `cosine`: đo độ giống nhau bằng góc giữa 2 vector item.
- `adjusted_cosine`: giống cosine nhưng giảm bias theo từng user.
- `jaccard`: đo theo tập user cùng xem.
- `bm25_cosine`: dùng BM25 để gán trọng số trước, rồi tính cosine.

---

## Slide 10: Cosine Similarity

Với cosine, mỗi item được xem như một vector user.

Ví dụ:

```text
Item A = [1, 0, 1, 1]
Item B = [1, 1, 0, 1]
```

Mỗi vị trí là một user:

- `1`: user có xem item.
- `0`: user không xem item.

Nếu 2 item có nhiều user giống nhau cùng xem, cosine similarity sẽ cao.

Công thức ý tưởng:

```text
cosine(A, B) = dot(A, B) / (norm(A) * norm(B))
```

---

## Slide 11: Code tính Cosine Similarity

Trong `train()`:

```python
item_norms = np.sqrt(x_work.power(2).sum(axis=0)).A1

sim = (x_work.T @ x_work).tocsr()
sim.setdiag(0.0)
```

Ý nghĩa:

- `x_work.T @ x_work` tạo ma trận item-item.
- Mỗi ô `[i, j]` là dot product giữa item `i` và item `j`.
- `setdiag(0.0)` xóa đường chéo, vì item không cần giống chính nó.

Sau đó:

```python
sim.data[start:end] /= denom
```

Đây là bước chia cho độ dài vector để ra cosine similarity.

---

## Slide 12: Jaccard Similarity

Jaccard dùng tập user đã xem item.

Gọi:

- A = tập user xem item A.
- B = tập user xem item B.

Công thức:

```text
Jaccard(A, B) = |A giao B| / |A hợp B|
```

Ví dụ:

```text
User xem A: {1, 2, 3}
User xem B: {2, 3, 4}

Giao = {2, 3} -> 2 user
Hợp = {1, 2, 3, 4} -> 4 user

Jaccard = 2 / 4 = 0.5
```

---

## Slide 13: Code tính Jaccard

Trong code:

```python
b = x.copy()
b.data = np.ones_like(b.data)
co_counts = (b.T @ b).tocsr()
```

Ý nghĩa:

- Chuyển mọi tương tác về 1.
- Chỉ quan tâm user có xem hay không.
- `co_counts[i, j]` = số user cùng xem item `i` và item `j`.

Sau đó:

```python
union = item_deg[row] + item_deg[cols] - inter
sim.data[start:end] = inter / (union + shrink)
```

Trong đó:

- `inter`: số user xem cả 2 item.
- `union`: số user xem ít nhất 1 trong 2 item.
- `shrink`: làm điểm bớt cao khi dữ liệu ít.

---

## Slide 14: IUF - Giảm item quá phổ biến

Hàm:

```python
_apply_iuf(x)
```

IUF là `Inverse User Frequency`.

Ý tưởng:

- Video quá phổ biến thì ai cũng xem.
- Nếu ai cũng xem, nó không nói nhiều về sở thích riêng.
- Vì vậy ta giảm trọng số của video quá phổ biến.

Ví dụ:

- Video trend có 1 triệu người xem.
- Video chuyên ngành chỉ có 1000 người xem.

Video chuyên ngành có thể nói rõ sở thích user hơn.

---

## Slide 15: BM25 Weighting

Hàm:

```python
_bm25_weight(x, bm25_k1, bm25_b)
```

BM25 giúp cân bằng dữ liệu trước khi tính similarity.

Nó xử lý 2 vấn đề:

- Item quá phổ biến không nên có trọng số quá lớn.
- User xem quá nhiều item không nên áp đảo toàn bộ model.

Nói đơn giản:

BM25 giúp model bớt bị lệch bởi các video quá nổi và user quá hoạt động.

---

## Slide 16: Adjusted Cosine

Hàm:

```python
_adjust_user_center(x)
```

Ý tưởng:

- Có user tương tác rất nhiều với mọi item.
- Có user tương tác rất ít.
- Nếu không chỉnh, hành vi cá nhân này có thể làm lệch similarity.

Adjusted cosine trừ đi giá trị trung bình của từng user:

```python
x.data[start:end] = row_vals - row_mean
```

Mục tiêu:

Giảm bias riêng của từng user trước khi tính item-item similarity.

---

## Slide 17: Significance Weighting

Hàm:

```python
_apply_significance_weight(sim, co_counts, beta)
```

`beta` là mức phạt cho cặp item có ít bằng chứng.

Công thức:

```text
hệ số phạt = co / (co + beta)
```

Trong đó:

- `co`: số user cùng xem cả 2 item.
- `beta`: mức phạt.

Ví dụ `beta = 10`:

```text
co = 1   -> 1 / 11   = 0.09
co = 100 -> 100 / 110 = 0.91
```

Nghĩa là:

- Ít user cùng xem -> giảm similarity mạnh.
- Nhiều user cùng xem -> giữ similarity gần như cũ.

---

## Slide 18: Top-k hàng xóm item

Hàm:

```python
_row_topk(sim, topk=neighbor_k)
```

Ý tưởng:

Mỗi item có thể giống rất nhiều item khác, nhưng ta chỉ giữ lại `neighbor_k` item giống nhất.

Ví dụ:

```python
neighbor_k = 100
```

Mỗi video chỉ lưu 100 video giống nó nhất.

Lợi ích:

- Ma trận similarity nhỏ hơn.
- Predict nhanh hơn.
- Giảm nhiễu từ các item similarity thấp.

---

## Slide 19: Vì sao dùng Sparse Matrix?

Dữ liệu recommendation thường rất lớn nhưng thưa.

Ví dụ:

- 26,000 user.
- 7,000 video.
- Không phải user nào cũng xem mọi video.

Nếu dùng ma trận thường, sẽ tốn rất nhiều bộ nhớ vì phần lớn ô là 0.

Sparse matrix chỉ lưu các ô khác 0.

Trong code dùng:

```python
scipy.sparse.csr_matrix
```

CSR phù hợp vì code thường truy cập theo từng hàng user/item.

---

## Slide 20: Hàm `predict()` làm gì?

Sau khi có model, dùng:

```python
rec_df = predict(model, k=10)
```

Hàm này tạo top-k recommendation cho từng user.

Luồng xử lý:

1. Lấy lịch sử item user đã xem.
2. Nhân với ma trận similarity.
3. Tạo điểm cho các item ứng viên.
4. Loại item user đã xem rồi.
5. Lấy top-k item điểm cao nhất.

---

## Slide 21: Công thức predict

Trong code:

```python
scores = (x[u] @ sim).toarray().ravel()
```

Ý nghĩa:

- `x[u]`: vector lịch sử của user `u`.
- `sim`: ma trận item-item similarity.
- `scores`: điểm gợi ý cho mọi item.

Ví dụ:

User đã xem video A và B.

Model sẽ cộng điểm từ:

- Các video giống A.
- Các video giống B.

Video nào giống nhiều video user đã xem thì score càng cao.

---

## Slide 22: Không gợi ý lại video đã xem

Trong `predict()`:

```python
seen = x[u].indices
scores[seen] = -np.inf
```

Ý nghĩa:

- `seen` là danh sách video user đã xem.
- Gán điểm của các video này thành `-inf`.
- Khi lấy top-k, các video đã xem sẽ không được chọn nữa.

Lý do:

Recommendation nên gợi ý nội dung mới, không gợi ý lại nội dung user đã xem.

---

## Slide 23: Popularity Penalty

Trong `predict()` có tham số:

```python
popularity_penalty_gamma
```

Nếu tham số này > 0:

```python
scores = scores / pop_penalty
```

Ý nghĩa:

- Video quá phổ biến sẽ bị giảm điểm.
- Tránh model chỉ gợi ý toàn video nổi tiếng.
- Giúp kết quả cá nhân hóa hơn.

---

## Slide 24: Output của `predict()`

Hàm `predict()` trả về DataFrame:

```python
return pd.DataFrame(rec_rows, columns=["user_id", "video_id", "score", "rank"])
```

Các cột:

- `user_id`: user được gợi ý.
- `video_id`: video được gợi ý.
- `score`: điểm model tính ra.
- `rank`: thứ hạng của video trong danh sách gợi ý.

Ví dụ:

| user_id | video_id | score | rank |
|---------|----------|-------|------|
| 0       | 199      | 3.60  | 1    |
| 0       | 214      | 3.43  | 2    |
| 0       | 682      | 3.35  | 3    |

---

## Slide 25: Ví dụ minh họa đơn giản

Giả sử:

- User 1 đã xem video A.
- Video A giống video B với điểm 0.9.
- Video A giống video C với điểm 0.6.
- Video A giống video D với điểm 0.2.

Khi predict cho User 1:

```text
B score cao nhất -> gợi ý rank 1
C score tiếp theo -> gợi ý rank 2
D score thấp hơn -> gợi ý rank 3
```

Nếu User 1 đã xem B rồi thì B bị loại khỏi danh sách.

---

## Slide 26: Ưu điểm của ItemCF

Ưu điểm:

- Dễ hiểu, dễ giải thích.
- Train tương đối nhanh với sparse matrix.
- Phù hợp khi muốn biết item nào giống item nào.
- Không cần thông tin nội dung video.
- Có thể dùng tốt với implicit feedback như view/click/like.

---

## Slide 27: Hạn chế của ItemCF

Hạn chế:

- Khó gợi ý item hoàn toàn mới chưa ai xem.
- Dễ bị ảnh hưởng bởi item quá phổ biến.
- Nếu user có quá ít lịch sử, recommendation có thể kém chính xác.
- Ma trận item-item có thể lớn nếu số item rất nhiều.

Trong code đã có một số cách giảm hạn chế:

- `use_iuf`
- `popularity_penalty_gamma`
- `significance_beta`
- `neighbor_k`
- `shrink`

---

## Slide 28: Tóm tắt thuật toán

ItemCF trong `models/itemcf.py` hoạt động như sau:

1. Nhận ma trận user-item.
2. Tính độ giống nhau giữa các item.
3. Có thể dùng cosine, jaccard, adjusted cosine hoặc BM25 cosine.
4. Giảm ảnh hưởng của item phổ biến hoặc cặp item ít bằng chứng nếu cần.
5. Mỗi item chỉ giữ top-k item giống nhất.
6. Khi predict, dùng item user đã xem để tìm item tương tự.
7. Loại bỏ item đã xem.
8. Trả về top-k recommendation.

---

## Slide 29: Câu nói ngắn để thuyết trình

Có thể trình bày ngắn gọn:

**"ItemCF là thuật toán gợi ý dựa trên độ giống nhau giữa các item. Model nhìn vào lịch sử tương tác của tất cả user để học xem video nào thường được xem cùng nhau. Sau đó, với mỗi user, model lấy các video user đã xem, tìm những video tương tự, loại bỏ video đã xem rồi, và trả về các video có điểm cao nhất."**

---

## Slide 30: Liên hệ với file output

Sau khi chạy model, kết quả được lưu ở:

```text
outputs/model_predictions/itemcf_recommendations.parquet
```

File này có các cột:

- `user_id`
- `video_id`
- `score`
- `rank`

Mỗi dòng nghĩa là:

**"Với user này, model gợi ý video này ở thứ hạng này với điểm số này."**

