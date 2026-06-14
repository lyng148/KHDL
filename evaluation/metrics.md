# Hướng dẫn Chi tiết về Các Chỉ số Đánh giá và Biểu đồ Gợi ý

Tài liệu này giải thích chi tiết các chỉ số đo lường hiệu năng (metrics) và ý nghĩa của các biểu đồ so sánh được sinh ra bởi script [metrics.py](file:///c:/Users/LynG/OneDrive%20-%20Hanoi%20University%20of%20Science%20and%20Technology/Desktop/kuairand-recommendation-system/evaluation/metrics.py).

---

## 1. Giải thích Các Chỉ số Đánh giá (Evaluation Metrics)

Hệ thống gợi ý sử dụng phương pháp chia dữ liệu **Temporal Leave-One-Out** (mỗi user có đúng 1 video thực tế làm đáp án kiểm thử $v_{\text{true}}$ trong tập Test). Dưới đây là ý nghĩa của từng chỉ số tại mốc cắt gợi ý $K$ (Top-$K$ kết quả gợi ý):

### 1.1. Recall@K (Độ bao phủ đáp án)

Recall@K đo lường khả năng của mô hình trong việc tìm ra (bao phủ được) các video mà người dùng thực sự muốn xem trong danh sách Top-$K$ gợi ý.

#### Công thức Tổng quát:
$$\text{Recall@K} = \frac{|\text{Gợi ý đúng trong Top-K}|}{|\text{Tổng số video thực tế user đã xem trong tập Test}|} = \frac{|\mathcal{R}_u \cap \mathcal{T}_u|}{|\mathcal{T}_u|}$$

Trong đó các ký hiệu đại diện cho:
*   **$\mathcal{R}_u$ (Recommendation List):** Tập hợp $K$ video do mô hình gợi ý cho user $u$ ($|\mathcal{R}_u| = K$).
*   **$\mathcal{T}_u$ (Test Set / Ground Truth):** Tập hợp các video user $u$ thực sự đã xem trong giai đoạn test.
*   **$\mathcal{R}_u \cap \mathcal{T}_u$:** Tập hợp các video gợi ý đúng (phần giao giữa danh sách gợi ý và danh sách xem thực tế).

#### Trường hợp Leave-One-Out (Project này):
Vì áp dụng phân tách Leave-One-Out, tập test của mỗi user chỉ chứa đúng **1 video duy nhất** ($|\mathcal{T}_u| = 1$), ký hiệu là $v_{\text{test}}$. Công thức thu gọn thành:
*   $$\text{Recall@K} = 1 \quad \text{nếu } v_{\text{test}} \in \mathcal{R}_u$$
*   $$\text{Recall@K} = 0 \quad \text{nếu } v_{\text{test}} \notin \mathcal{R}_u$$

*Ý nghĩa:* Tỷ lệ Recall@K trung bình của toàn bộ $M$ user thực chất là **tỷ lệ phần trăm người dùng mà hệ thống gợi ý trúng** video đích trong Top-$K$.

---

### 1.2. HitRate@K (Tỷ lệ tìm trúng)

HitRate@K đo lường xem có ít nhất một tương tác đúng xuất hiện trong danh sách gợi ý Top-$K$ hay không.

#### Công thức:
$$\text{HitRate@K} = \begin{cases} 
1 & \text{nếu } |\mathcal{R}_u \cap \mathcal{T}_u| \ge 1 \\
0 & \text{nếu } |\mathcal{R}_u \cap \mathcal{T}_u| = 0 
\end{cases}$$

*   **So sánh với Recall:** 
    *   Trong các bài toán thông thường (tập test có nhiều video), HitRate chỉ cần trúng **ít nhất 1 video** là được tính điểm tối đa ($1$), trong khi Recall đòi hỏi phải trúng **càng nhiều càng tốt** trên tổng số video test.
    *   Trong bài toán Leave-One-Out (tập test chỉ có đúng 1 video), điều kiện "trúng ít nhất 1 video" tương đương hoàn toàn với "trúng video duy nhất đó". Do đó **HitRate@K và Recall@K có giá trị bằng nhau**.

---

### 1.3. NDCG@K (Normalized Discounted Cumulative Gain - Chỉ số xếp hạng chuẩn hóa)

NDCG là chỉ số đo lường **chất lượng sắp xếp thứ hạng (ranking quality)** của danh sách gợi ý. Nó đánh giá xem mô hình có đưa được các video chính xác lên các vị trí đầu tiên (vị trí đắc địa) hay không.

#### Công thức Tổng quát:
$$\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

Trong đó các ký hiệu được định nghĩa như sau:

1.  **$\text{DCG@K}$ (Discounted Cumulative Gain - Độ lợi tích lũy giảm dần):**
    $$\text{DCG@K} = \sum_{i=1}^{K} \frac{2^{rel_i} - 1}{\log_2(i + 1)}$$
    *   **$i$:** Vị trí (rank) của video trong danh sách gợi ý (chạy từ vị trí số 1 đến vị trí thứ $K$).
    *   **$rel_i$ (Relevance):** Độ liên quan/hữu ích của video ở vị trí thứ $i$. Trong bài toán phản hồi ẩn nhị phân (implicit feedback):
        *   $rel_i = 1$ nếu video gợi ý ở vị trí thứ $i$ trùng khớp với video thực tế trong tập test.
        *   $rel_i = 0$ nếu video đó sai (người dùng không xem).
        *   *Phép toán $2^{rel_i} - 1$ sẽ bằng $1$ nếu trúng và bằng $0$ nếu trượt.*
    *   **$\log_2(i + 1)$:** Hệ số phạt vị trí (Discounting factor). Khi vị trí gợi ý $i$ càng lớn (tức là bị đẩy xuống phía dưới danh sách), giá trị $\log_2(i+1)$ sẽ tăng lên, làm giảm (discount) giá trị đóng góp của video đó vào tổng điểm $\text{DCG}$.
2.  **$\text{IDCG@K}$ (Ideal DCG - DCG Lý tưởng):**
    Là điểm số $\text{DCG}$ tốt nhất có thể đạt được nếu mô hình của bạn sắp xếp danh sách một cách hoàn hảo (tức là xếp toàn bộ các video gợi ý đúng lên ngay đầu danh sách từ vị trí số 1 trở đi).

#### Công thức Thu gọn trong bài toán Leave-One-Out (Project này):
Vì mỗi user chỉ có đúng **1 video đáp án duy nhất**, điểm lý tưởng nhất $\text{IDCG@K}$ thu được khi xếp video đúng này vào ngay vị trí đầu tiên ($i=1$):
$$\text{IDCG@K} = \frac{2^1 - 1}{\log_2(1 + 1)} = \frac{1}{1} = 1$$

Giả sử video đáp án đúng nằm ở vị trí thứ $p$ ($p \le K$) trong danh sách gợi ý của mô hình:
$$\text{DCG@K} = \frac{2^1 - 1}{\log_2(p + 1)} = \frac{1}{\log_2(p + 1)}$$

Thay vào công thức NDCG ta thu được công thức thu gọn:
$$\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}} = \frac{1}{\log_2(p + 1)}$$

*   **$p$ (position):** Vị trí của video gợi ý đúng (ví dụ: hạng 1, hạng 2,..., hạng K).
*   Nếu không có video gợi ý đúng nào nằm trong Top-K ($p > K$), điểm $\text{NDCG@K} = 0$.

#### Ví dụ trực quan so sánh 2 Mô hình gợi ý Top 10 ($K=10$):
Giả sử đáp án của User A là **Video 88**.
*   **Mô hình X gợi ý:** Video 88 ở **vị trí số 1** ($p=1$).
    $$\text{NDCG@10} = \frac{1}{\log_2(1 + 1)} = \frac{1}{1} = \mathbf{1.0}$$
*   **Mô hình Y gợi ý:** Video 88 ở **vị trí số 9** ($p=9$).
    $$\text{NDCG@10} = \frac{1}{\log_2(9 + 1)} = \frac{1}{\log_2(10)} \approx \frac{1}{3.32} \approx \mathbf{0.30}$$

*Nhận xét:* Cả hai mô hình đều đoán trúng Video 88 (điểm Recall@10 của cả hai đều bằng $1.0$). Nhưng mô hình X tốt hơn hẳn vì đưa Video 88 lên vị trí đầu tiên, giúp người dùng nhìn thấy ngay mà không cần cuộn màn hình xuống dưới. NDCG đã phản ánh chính xác sự vượt trội này (1.0 vs 0.3).

---

### 1.4. MRR@K (Mean Reciprocal Rank - Hạng nghịch đảo trung bình)

MRR đo lường tốc độ tiếp cận của người dùng đối với gợi ý đúng đầu tiên. Nó đánh giá xem mô hình có đưa được kết quả đúng lên thứ hạng thật cao hay không, nhưng thang điểm bị giảm lũy kế rất nhanh.

#### Công thức Tổng quát:
$$\text{MRR@K} = \frac{1}{|U_{\text{eval}}|} \sum_{u=1}^{|U_{\text{eval}}|} \frac{1}{p_u}$$

Trong đó:
*   **$|U_{\text{eval}}|$**: Tổng số lượng user được đưa vào đánh giá.
*   **$p_u$ (Position/Rank)**: Vị trí xếp hạng của video gợi ý đúng đầu tiên của user $u$.
*   Nếu không có video gợi ý đúng nào cho user $u$ trong Top-$K$, ta gán $\frac{1}{p_u} = 0$.

*Ý nghĩa:* 
*   Nếu gợi ý đúng nằm ở vị trí số 1 ($p=1$), điểm số đạt tối đa $1/1 = 1.0$.
*   Nếu bị đẩy xuống vị trí số 2 ($p=2$), điểm chỉ còn $1/2 = 0.5$.
*   Vị trí số 10 ($p=10$), điểm chỉ còn $1/10 = 0.1$. 
*   *Phản ánh thực tế:* Người dùng app video ngắn rất lười cuộn màn hình. Nếu gợi ý không trúng ngay trong 2-3 video đầu tiên, hiệu quả trải nghiệm sẽ giảm rất mạnh.

---

### 1.5. MAP@K (Mean Average Precision)

MAP đo lường độ chính xác trung bình của các gợi ý đúng trên toàn bộ danh sách.

#### Công thức Tổng quát:
$$\text{MAP@K} = \frac{1}{|U|} \sum_{u=1}^{|U|} \text{AP}_u@K$$

Trong đó $\text{AP}_u@K$ (Average Precision của user $u$ tại mốc $K$) được tính bằng:
$$\text{AP}_u@K = \frac{1}{\min(|\mathcal{T}_u|, K)} \sum_{i=1}^{K} P(i) \times rel_i$$
*   **$P(i)$ (Precision at i)**: Tỷ lệ gợi ý đúng tính từ đầu danh sách đến vị trí $i$.
*   **$rel_i$**: Bằng $1$ nếu video vị trí $i$ là đúng, bằng $0$ nếu sai.

#### Trường hợp Leave-One-Out (Project này):
Do mỗi user chỉ có tối đa 1 tương tác đích đúng ($|\mathcal{T}_u| = 1$) ở vị trí thứ $p$, công thức rút gọn của AP cho 1 user chỉ đơn giản là:
$$\text{AP}_u@K = \frac{1}{p} \quad (\text{với } p \le K)$$
Do đó, trong kịch bản này, **MAP@K có giá trị tương đồng hoàn toàn với MRR@K**.

---

### 1.6. Item Coverage@K (Độ bao phủ của hệ thống gợi ý)

Coverage đo lường mức độ phân phối đề xuất đều khắp kho dữ liệu, đánh giá xem mô hình có bị thiên vị nặng nề (popularity bias) hay không.

#### Công thức:
$$\text{Coverage@K} = \frac{\left| \bigcup_{u \in U} \mathcal{R}_u(K) \right|}{|\mathcal{I}|}$$

Trong đó các ký hiệu đại diện cho:
*   **$\mathcal{R}_u(K)$**: Tập hợp Top-$K$ video gợi ý cho user $u$.
*   **$\bigcup_{u \in U} \mathcal{R}_u(K)$**: Phép hợp (Union) tất cả các video gợi ý của mọi user (mỗi video đếm 1 lần).
*   **$|\mathcal{I}|$**: Tổng số lượng video có trong toàn bộ hệ thống (ví dụ trong project này là 7,583 videos).

*Ý nghĩa:* Nếu Coverage@50 bằng $3,628 / 7,583 \approx 47.8\%$, có nghĩa là thuật toán của bạn đã giới thiệu được gần một nửa số lượng video trong kho cho người dùng. Nếu Coverage chỉ bằng $118$ (như thuật toán Popularity), nghĩa là thuật toán chỉ xoay vòng gợi ý đúng 118 video hot nhất cho tất cả mọi người, bỏ rơi hoàn toàn hơn 7,400 video còn lại.

---

---

## 2. Giải thích Ý nghĩa Các Biểu đồ (Figures) sinh ra bởi `metrics.py`

Khi chạy script, 5 biểu đồ sau được xuất ra thư mục `outputs/evaluation/`:

### 2.1. Biểu đồ cột so sánh tổng hợp (`model_comparison_bar_plot.png`)
*   **Nội dung:** So sánh trực diện điểm số **Recall@50**, **NDCG@50** và **MRR@50** của tất cả các mô hình đang thử nghiệm.
*   **Mục đích slide:** Đây là hình ảnh "mở bài" phần kết quả để hội đồng phản biện thấy ngay mô hình nào là nhà vô địch về mặt độ chính xác (ví dụ: Two-stage GBM thường có cột cao vượt trội so với Popularity baseline).

### 2.2. Biểu đồ xu hướng Recall (`recall_trend_plot.png`)
*   **Nội dung:** Đường biểu diễn Recall chạy qua các mốc K: 10, 20, 50, 100.
*   **Mục đích slide:** Cho thấy Recall luôn tăng khi ta cho phép gợi ý nhiều video hơn. Đường của mô hình tốt sẽ luôn nằm phía trên các mô hình yếu tại mọi mốc K.

### 2.3. Biểu đồ xu hướng NDCG (`ndcg_trend_plot.png`)
*   **Nội dung:** Đường biểu diễn NDCG chạy qua các mốc K: 10, 20, 50, 100.
*   **Mục đích slide:** Đánh giá độ ổn định xếp hạng. Một mô hình tốt (như Two-stage GBM) sẽ có đường NDCG dốc lên ở các mốc đầu (gợi ý chuẩn xác ngay từ Top-10, Top-20).

### 2.4. Biểu đồ Bong bóng đánh đổi (`accuracy_vs_diversity_bubble.png`)
*   **Nội dung:** Trục đứng là độ chính xác (NDCG@50), trục ngang là độ đa dạng (Coverage@50).
*   **Mục đích slide:** Chỉ ra sự đánh đổi kinh điển trong RecSys.
    *   Mô hình *Popularity* có thể chính xác trung bình nhưng độ phủ cực kém (nằm ở góc trái).
    *   Mô hình *Collaborative Filtering (ItemCF, ALS)* có độ phủ cực cao nhưng đôi khi độ chính xác bị giảm nhẹ.
    *   *Mục tiêu:* Chứng minh mô hình của bạn đã cân bằng tốt hai yếu tố này như thế nào (nằm gần góc trên bên phải).

### 2.5. Biểu đồ Radar mạng nhện (`model_comparison_radar.png`)
*   **Nội dung:** Biểu đồ mạng nhện biểu diễn 4 chiều: Recall, NDCG, MRR và Coverage.
*   **Mục đích slide:** Đưa ra kết luận tổng quan cuối cùng về hiệu năng đa mục tiêu. Mô hình nào có diện tích mạng nhện bao phủ lớn nhất chính là mô hình toàn diện và tối ưu nhất của project.
