# ItemCF - Thuật toán gợi ý dựa trên item

**Ý tưởng chính:**  
ItemCF học xem **video/item nào giống video/item nào** dựa trên hành vi của user. Nếu nhiều user xem cả video A và video B, thì A và B được coi là giống nhau. Khi một user đã xem A, model có thể gợi ý B nếu B giống A và user chưa xem B.

**Input:** ma trận user-item `interactions`

- Hàng = user
- Cột = video/item
- Giá trị khác 0 = user đã xem/tương tác với video đó

**Các bước trong `train()`**

1. Chuẩn hóa ma trận về dạng sparse CSR để tiết kiệm bộ nhớ.
2. Tính độ giống nhau giữa các item bằng `cosine`, `jaccard`, `adjusted_cosine` hoặc `bm25_cosine`.
3. Có thể giảm ảnh hưởng của video quá phổ biến bằng `IUF` hoặc `BM25`.
4. Có thể phạt các cặp item có ít user cùng xem bằng `significance_beta`.
5. Với mỗi item, chỉ giữ `neighbor_k` item giống nhất bằng `_row_topk()`.

**Công thức predict chính**

```python
scores = x[u] @ sim
```

- `x[u]`: các video user `u` đã xem
- `sim`: ma trận item-item similarity
- `scores`: điểm gợi ý cho các video mới

Sau đó model loại bỏ video user đã xem:

```python
scores[seen] = -np.inf
```

**Output:** bảng recommendation gồm:

| user_id | video_id | score | rank |
|---------|----------|-------|------|
| user cần gợi ý | video được gợi ý | điểm model | thứ hạng |

**Tóm tắt một câu:**  
ItemCF lấy các video user đã xem, tìm những video tương tự nhất, bỏ video đã xem rồi, sau đó trả về top-k video có điểm cao nhất.
