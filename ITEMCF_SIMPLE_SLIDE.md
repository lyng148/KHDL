# ItemCF - Item-based Collaborative Filtering

## Định nghĩa

ItemCF là một thuật toán gợi ý thuộc nhóm **Collaborative Filtering**.  
Thuật toán này dựa trên giả định:

**Nếu hai item thường được nhiều user tương tác cùng nhau, thì hai item đó có mức độ tương tự cao.**

Thay vì tìm các user giống nhau, ItemCF tập trung tính toán **độ tương tự giữa các item**.

## Đầu vào

Dữ liệu đầu vào là ma trận user-item:

- Mỗi hàng biểu diễn một user.
- Mỗi cột biểu diễn một item/video.
- Giá trị khác 0 biểu diễn việc user đã tương tác với item đó.

## Nguyên lý hoạt động

1. Xây dựng ma trận tương tác user-item từ dữ liệu lịch sử.
2. Tính độ tương tự giữa từng cặp item dựa trên các user đã tương tác với chúng.
3. Với mỗi item, chỉ lưu lại một số item có độ tương tự cao nhất để giảm nhiễu và tăng tốc độ dự đoán.
4. Khi gợi ý cho một user, thuật toán dựa vào các item user đã tương tác để tính điểm cho các item chưa xem.
5. Các item đã được user tương tác sẽ bị loại bỏ khỏi danh sách gợi ý.
6. Trả về top item có điểm dự đoán cao nhất.

## Liên hệ với code `itemcf.py`

- `train()` tạo ma trận **item-item similarity**.
- `_row_topk()` giữ lại các item tương tự nhất cho mỗi item.
- `predict()` tính điểm và sinh danh sách gợi ý cho từng user.

## Đầu ra

Kết quả là danh sách recommendation gồm:

| user_id | video_id | score | rank |
|---------|----------|-------|------|
| User cần gợi ý | Video được gợi ý | Điểm dự đoán | Thứ hạng |

## Tóm tắt

**ItemCF học quan hệ tương tự giữa các item từ hành vi của nhiều user, sau đó sử dụng các item mà một user đã tương tác để gợi ý những item tương tự nhưng user chưa xem.**
