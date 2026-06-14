# Lý thuyết SVD (Singular Value Decomposition) và Ứng dụng trong Gợi ý Video

> **Tài liệu này giải thích CHI TIẾT từ gốc rễ toán học đến cách áp dụng SVD vào bài toán gợi ý video trên tập dữ liệu KuaiRand-Pure.**

---

## Mục lục

1. [SVD là gì? — Giải thích đơn giản nhất](#1-svd-là-gì--giải-thích-đơn-giản-nhất)
2. [Công thức Toán học của SVD](#2-công-thức-toán-học-của-svd)
3. [Ý nghĩa Hình học — SVD = 3 phép biến đổi](#3-ý-nghĩa-hình-học--svd--3-phép-biến-đổi)
4. [Singular Values (Trị riêng đơn trị) — Quan trọng cỡ nào?](#4-singular-values-trị-riêng-đơn-trị--quan-trọng-cỡ-nào)
5. [Truncated SVD — Tại sao phải cắt bớt?](#5-truncated-svd--tại-sao-phải-cắt-bớt)
6. [SVD trong Recommendation System — Tại sao dùng được?](#6-svd-trong-recommendation-system--tại-sao-dùng-được)
7. [So sánh Traditional SVD vs FunkSVD](#7-so-sánh-traditional-svd-vs-funksvd)
8. [Áp dụng vào Project KuaiRand — Toàn bộ Pipeline](#8-áp-dụng-vào-project-kuairand--toàn-bộ-pipeline)
9. [Giải thích chi tiết từng hàm trong svd.py](#9-giải-thích-chi-tiết-từng-hàm-trong-svdpy)
10. [Ví dụ Minh họa Trực quan](#10-ví-dụ-minh-họa-trực-quan)
11. [Quy trình Chạy và Đánh giá Mô hình](#11-quy-trình-chạy-và-đánh-giá-mô-hình)

---

## 1. SVD là gì? — Giải thích đơn giản nhất

### 1.1. Một câu duy nhất

**SVD (Singular Value Decomposition — Phân rã Giá trị Đơn trị)** là một phép toán trong đại số tuyến tính, cho phép **tách bất kỳ ma trận nào** thành tích của **3 ma trận đơn giản hơn**.

### 1.2. Ví dụ đời thực để hiểu SVD

Hãy tưởng tượng bạn có một bảng điểm khổng lồ như thế này:

```
                Toán    Lý    Hóa    Văn    Sử    Địa
Học sinh A       9      8      9      3      4      3
Học sinh B       3      4      3      9      8      9
Học sinh C       8      7      8      4      5      4
Học sinh D       4      3      4      8      9      8
```

Nhìn vào bảng này, bạn có thể nhận ra một **quy luật ẩn** (latent pattern):
- Có 2 nhóm học sinh: **nhóm giỏi Tự nhiên** (A, C) và **nhóm giỏi Xã hội** (B, D).
- Có 2 nhóm môn: **nhóm Tự nhiên** (Toán, Lý, Hóa) và **nhóm Xã hội** (Văn, Sử, Địa).

Thay vì lưu trữ toàn bộ bảng 4×6 = 24 ô, SVD giúp ta **nén** bảng này thành:
- **Vector Học sinh** (mỗi học sinh chỉ cần 2 số: mức giỏi Tự nhiên + mức giỏi Xã hội).
- **Vector Môn học** (mỗi môn chỉ cần 2 số: mức thuộc Tự nhiên + mức thuộc Xã hội).

> **Đây chính xác là những gì SVD làm:** Tìm ra các **đặc trưng ẩn (latent features)** mà mắt thường không thấy trực tiếp, rồi biểu diễn dữ liệu gốc bằng các đặc trưng ẩn đó.

### 1.3. Tại sao gọi là "Phân rã"?

Vì SVD **tách (decompose)** một ma trận lớn phức tạp thành tích của 3 ma trận nhỏ hơn, đơn giản hơn:

$$\underbrace{X}_{\text{Ma trận gốc}} = \underbrace{U}_{\text{Ma trận trái}} \times \underbrace{\Sigma}_{\text{Ma trận đường chéo}} \times \underbrace{V^T}_{\text{Ma trận phải}}$$

Giống như ta phân tích số $12 = 2 \times 2 \times 3$ (tích các thừa số nguyên tố), SVD phân tích một ma trận thành tích các ma trận "cơ bản" hơn.

---

## 2. Công thức Toán học của SVD

### 2.1. Định lý SVD (Phát biểu chính thức)

> **Định lý:** Cho bất kỳ ma trận thực $X$ kích thước $M \times N$ (trong đó $M$ là số hàng, $N$ là số cột), luôn tồn tại phân rã:

$$X = U \cdot \Sigma \cdot V^T$$

Trong đó:

| Ký hiệu | Kích thước | Tên gọi | Ý nghĩa |
|:---:|:---:|:---|:---|
| $X$ | $M \times N$ | Ma trận dữ liệu gốc | Bảng dữ liệu ban đầu (ví dụ: bảng User × Video) |
| $U$ | $M \times M$ | Ma trận trực giao trái (Left Singular Vectors) | Mỗi hàng = vector đặc trưng ẩn của 1 **hàng** (1 User) |
| $\Sigma$ | $M \times N$ | Ma trận đường chéo (Singular Values) | Đường chéo chứa các số $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$, đo **mức quan trọng** của từng chiều ẩn |
| $V^T$ | $N \times N$ | Ma trận trực giao phải (Right Singular Vectors) | Mỗi cột = vector đặc trưng ẩn của 1 **cột** (1 Video) |

### 2.2. "Trực giao" nghĩa là gì?

Ma trận **trực giao (orthogonal)** là ma trận mà các cột (hoặc hàng) của nó **vuông góc với nhau** và có **độ dài bằng 1**.

Tính chất quan trọng: $U^T U = I$ (ma trận đơn vị) và $V^T V = I$.

> **Hiểu đơn giản:** Các chiều đặc trưng ẩn mà SVD tìm ra là **hoàn toàn độc lập** với nhau. Chiều "thích Hài kịch" không bị lẫn lộn với chiều "thích Nấu ăn".

### 2.3. "Ma trận đường chéo" nghĩa là gì?

Ma trận $\Sigma$ chỉ có giá trị trên **đường chéo chính** (tất cả các ô khác đều bằng 0):

$$\Sigma = \begin{pmatrix} \sigma_1 & 0 & 0 & \cdots \\ 0 & \sigma_2 & 0 & \cdots \\ 0 & 0 & \sigma_3 & \cdots \\ \vdots & \vdots & \vdots & \ddots \end{pmatrix}$$

Các giá trị $\sigma_1, \sigma_2, \sigma_3, \dots$ gọi là **singular values (trị riêng đơn trị)**, luôn **sắp xếp giảm dần**: $\sigma_1 \ge \sigma_2 \ge \sigma_3 \ge \dots \ge 0$.

### 2.4. Phép nhân ma trận là gì? (Ôn lại nhanh)

Nếu bạn chưa nhớ rõ, phép nhân 2 ma trận $A$ (kích thước $m \times p$) và $B$ (kích thước $p \times n$) cho kết quả ma trận $C$ (kích thước $m \times n$), trong đó mỗi ô tính bằng:

$$C_{i,j} = \sum_{d=1}^{p} A_{i,d} \times B_{d,j}$$

Nghĩa là: **lấy hàng $i$ của A nhân lần lượt với cột $j$ của B, rồi cộng lại**.

Ví dụ:

$$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \times \begin{pmatrix} 5 \\ 6 \end{pmatrix} = \begin{pmatrix} 1 \times 5 + 2 \times 6 \\ 3 \times 5 + 4 \times 6 \end{pmatrix} = \begin{pmatrix} 17 \\ 39 \end{pmatrix}$$

---

## 3. Ý nghĩa Hình học — SVD = 3 phép biến đổi

Đây là phần **quan trọng nhất** để hiểu SVD một cách trực giác.

### 3.1. Ma trận = Phép biến đổi hình học

Trong đại số tuyến tính, mọi ma trận đều tương ứng với một **phép biến đổi hình học** (xoay, co giãn, lật, v.v.) khi nhân với một vector.

SVD nói rằng: **Bất kỳ phép biến đổi nào cũng có thể tách thành 3 bước đơn giản:**

```
Bước 1: Xoay         Bước 2: Co giãn        Bước 3: Xoay lần nữa
  (V^T)                 (Σ)                    (U)
    ↓                    ↓                      ↓
Xoay hệ trục       Kéo dãn/nén ép         Xoay lại hệ trục
để căn chỉnh        theo từng trục         về vị trí cuối cùng
```

### 3.2. Minh họa bằng hình ảnh

Hãy tưởng tượng bạn có một hình tròn (tập hợp các điểm trên đường tròn đơn vị):

```
Hình tròn ban đầu     Sau V^T (xoay)      Sau Σ (co giãn)      Sau U (xoay lại)
                                                                        
     ●●●               ●●●                 ●●●●●●               ●●●●
   ●     ●            ●     ●             ●        ●           ●●    ●●
  ●       ●          ●       ●            ●          ●         ●        ●
   ●     ●            ●     ●             ●        ●           ●●    ●●
     ●●●               ●●●                 ●●●●●●               ●●●●
                                                                        
  (Hình tròn)       (Vẫn hình tròn,     (Trở thành Elip -   (Elip bị xoay
                     chỉ xoay góc)       bị kéo dãn theo     nghiêng đi)
                                          các trục)
```

> **Kết luận:** SVD cho ta biết rằng bất kỳ phép biến đổi tuyến tính nào cũng biến hình tròn thành hình elip. Các **singular values** ($\sigma_1, \sigma_2, \dots$) chính là **độ dài các bán trục** của hình elip đó.

### 3.3. Tại sao điều này quan trọng?

- $\sigma_1$ (trị riêng lớn nhất) = bán trục dài nhất = **hướng biến động mạnh nhất** của dữ liệu = **đặc trưng quan trọng nhất**.
- $\sigma_2$ = bán trục dài thứ hai = **hướng biến động mạnh thứ hai** = **đặc trưng quan trọng thứ hai**.
- $\sigma_k$ nhỏ gần bằng 0 = hướng biến động yếu = **nhiễu (noise)**, có thể bỏ qua.

---

## 4. Singular Values (Trị riêng đơn trị) — Quan trọng cỡ nào?

### 4.1. Đo lường "lượng thông tin"

Mỗi singular value $\sigma_i$ đo lường **lượng thông tin (variance/energy)** mà chiều ẩn thứ $i$ nắm giữ.

**Tỷ lệ thông tin** mà $k$ chiều đầu tiên giữ lại:

$$\text{Tỷ lệ thông tin} = \frac{\sigma_1^2 + \sigma_2^2 + \dots + \sigma_k^2}{\sigma_1^2 + \sigma_2^2 + \dots + \sigma_r^2} \times 100\%$$

(trong đó $r$ là hạng — rank — của ma trận, tức tổng số singular values khác 0).

### 4.2. Ví dụ cụ thể

Giả sử ma trận User-Video có các singular values: $\sigma = [100, 50, 20, 5, 2, 0.5, 0.1, \dots]$

- **Giữ 1 chiều:** Nắm giữ $\frac{100^2}{100^2+50^2+20^2+\dots} \approx 78\%$ thông tin.
- **Giữ 2 chiều:** Nắm giữ $\frac{100^2+50^2}{\text{tổng}} \approx 97\%$ thông tin.
- **Giữ 3 chiều:** Nắm giữ $\approx 99.7\%$ thông tin.

> **Kết luận:** Chỉ cần giữ **vài chiều đầu tiên** là đã nắm bắt được gần như toàn bộ quy luật trong dữ liệu. Các chiều sau chỉ là nhiễu ngẫu nhiên.

### 4.3. Tại sao sắp xếp giảm dần?

Đây là tính chất tự nhiên của SVD. Chiều đầu tiên luôn giải thích **nhiều biến động nhất** (giống như "thành phần chính" trong PCA). SVD tự động sắp xếp các chiều ẩn từ **quan trọng nhất** đến **ít quan trọng nhất**.

---

## 5. Truncated SVD — Tại sao phải cắt bớt?

### 5.1. Vấn đề: Ma trận quá lớn

Trong project KuaiRand, ma trận tương tác có kích thước khoảng $27{,}000 \times 7{,}500$ (27 nghìn users × 7.5 nghìn videos).

SVD đầy đủ sẽ tạo ra:
- $U$: kích thước $27{,}000 \times 27{,}000$ → **729 triệu ô** 😱
- $\Sigma$: kích thước $27{,}000 \times 7{,}500$
- $V^T$: kích thước $7{,}500 \times 7{,}500$ → **56 triệu ô**

Quá tốn bộ nhớ và thời gian tính toán!

### 5.2. Giải pháp: Truncated SVD (SVD Thu gọn)

Thay vì giữ toàn bộ, ta chỉ giữ lại **$k$ trị riêng lớn nhất** ($k$ rất nhỏ so với $M$ và $N$):

$$X \approx U_k \cdot \Sigma_k \cdot V_k^T$$

Trong đó:
- $U_k$: chỉ giữ **$k$ cột đầu** → kích thước $M \times k$
- $\Sigma_k$: chỉ giữ **$k$ giá trị đường chéo đầu** → kích thước $k \times k$
- $V_k^T$: chỉ giữ **$k$ hàng đầu** → kích thước $k \times N$

### 5.3. Ví dụ với project KuaiRand (k = 100)

| Thành phần | SVD đầy đủ | Truncated SVD (k=100) | Tiết kiệm |
|:---|:---:|:---:|:---:|
| Ma trận $U$ | $27{,}000 \times 27{,}000$ | $27{,}000 \times 100$ | **giảm 270 lần** |
| Ma trận $\Sigma$ | $27{,}000 \times 7{,}500$ | $100 \times 100$ | gần như không đáng kể |
| Ma trận $V^T$ | $7{,}500 \times 7{,}500$ | $100 \times 7{,}500$ | **giảm 75 lần** |

### 5.4. Tại sao "cắt bớt" mà vẫn chính xác?

Đây là nhờ **Định lý xấp xỉ hạng thấp tốt nhất (Eckart–Young–Mirsky theorem)**:

> Trong tất cả các ma trận hạng $k$, ma trận $U_k \Sigma_k V_k^T$ là **xấp xỉ tốt nhất** của ma trận $X$ gốc, theo nghĩa sai số Frobenius:
> $$\|X - U_k \Sigma_k V_k^T\|_F = \sqrt{\sigma_{k+1}^2 + \sigma_{k+2}^2 + \dots + \sigma_r^2}$$

**Dịch nôm na:** Nếu các trị riêng bị cắt bỏ ($\sigma_{k+1}, \sigma_{k+2}, \dots$) rất nhỏ, thì sai số xấp xỉ cũng rất nhỏ → thông tin gần như không bị mất.

### 5.5. Gộp $\Sigma$ vào $U$ — Trick quan trọng trong code

Trong code thực tế, ta thường **gộp** ma trận đường chéo $\Sigma_k$ vào $U_k$ để đơn giản hóa:

$$U_{\text{final}} = U_k \cdot \Sigma_k \quad \text{(kích thước } M \times k \text{)}$$
$$V_{\text{final}}^T = V_k^T \quad \text{(kích thước } k \times N \text{)}$$

Khi đó, dự đoán chỉ cần **1 phép nhân ma trận**:

$$\hat{X} = U_{\text{final}} \cdot V_{\text{final}}^T$$

> **Trong code `svd.py`:** Hàm `svd.fit_transform(x_prep)` của sklearn trả về $U \cdot \Sigma$ đã gộp sẵn (không phải $U$ thuần). Đó là lý do biến `U` trong code thực ra là $U_k \cdot \Sigma_k$.

### 5.6. Truncated SVD vs PCA — Tại sao không dùng PCA?

| Tiêu chí | PCA | Truncated SVD |
|:---|:---|:---|
| **Bước đầu tiên** | Phải **trừ trung bình** (mean centering) mỗi cột | **Không cần** trừ trung bình |
| **Với ma trận thưa** | Trừ trung bình → ma trận **dày đặc** → **tốn bộ nhớ cực kỳ** | Hoạt động trực tiếp trên **ma trận thưa** → **tiết kiệm bộ nhớ** |
| **Kết quả** | Giống nhau (PCA thực chất là SVD sau khi trừ trung bình) | Giống nhau |

> **Kết luận:** Với ma trận User-Video thưa thớt (99%+ ô bằng 0), **bắt buộc phải dùng Truncated SVD** thay vì PCA để tránh phá vỡ tính thưa và gây tràn bộ nhớ.

---

## 6. SVD trong Recommendation System — Tại sao dùng được?

### 6.1. Bài toán Gợi ý = Bài toán "Điền vào chỗ trống"

Hãy tưởng tượng bảng tương tác User-Video:

```
              Video 0   Video 1   Video 2   Video 3   Video 4
   User 0       1         ?         1         ?         ?
   User 1       ?         1         ?         1         ?
   User 2       1         ?         1         ?         1
   User 3       ?         1         ?         1         1
```

- `1` = User đã xem Video đó.
- `?` = User chưa xem → **Ta cần dự đoán: User có thích Video này không?**

### 6.2. Ý tưởng cốt lõi: "Người giống nhau sẽ thích thứ giống nhau"

Đây là nguyên lý **Collaborative Filtering (Lọc cộng tác)**:

- User 0 và User 2 đều xem Video 0 và Video 2 → Họ **có gu giống nhau**.
- User 2 còn xem Video 4 → Ta nên **gợi ý Video 4 cho User 0**.

### 6.3. SVD làm điều này như thế nào?

**Bước 1:** SVD phân rã ma trận tương tác thưa thớt thành 2 ma trận nhỏ (sau khi gộp $\Sigma$):
- $U$ ($M \times k$): Mỗi hàng là **vector gu** của 1 user (gu = sở thích).
- $V^T$ ($k \times N$): Mỗi cột là **vector đặc tính** của 1 video.

**Bước 2:** Dự đoán xem User $u$ có thích Video $v$ không bằng **tích vô hướng (dot product)**:

$$\text{Score}(u, v) = \vec{u} \cdot \vec{v} = \sum_{d=1}^{k} U_{u,d} \times V^T_{d,v}$$

**Bước 3:** Sắp xếp tất cả video theo điểm số giảm dần, lấy Top-K video có điểm cao nhất → **Đó là danh sách gợi ý!**

### 6.4. Tích vô hướng (Dot Product) — Giải thích kỹ

Tích vô hướng đo **mức độ giống nhau về hướng** giữa 2 vector.

```
Trường hợp 1: Cùng hướng (Score cao → Gợi ý mạnh)
User gu:  [0.9, 0.1]  (thích Hài, không thích Nấu ăn)
Video:    [0.8, 0.2]  (video Hài kịch)
Score = 0.9×0.8 + 0.1×0.2 = 0.72 + 0.02 = 0.74 ✅ Điểm cao!

Trường hợp 2: Ngược hướng (Score thấp → Không gợi ý)
User gu:  [0.9, 0.1]  (thích Hài, không thích Nấu ăn)
Video:    [0.1, 0.9]  (video Nấu ăn)
Score = 0.9×0.1 + 0.1×0.9 = 0.09 + 0.09 = 0.18 ❌ Điểm thấp!

Trường hợp 3: Vuông góc (Score ≈ 0 → Không liên quan)
User gu:  [0.9, 0.0]  (thích Hài, trung lập Nấu ăn)
Video:    [0.0, 0.8]  (video Nấu ăn thuần túy)
Score = 0.9×0.0 + 0.0×0.8 = 0.00 😐 Không liên quan
```

### 6.5. Không gian ẩn (Latent Space) — Hiểu qua ví dụ

Mỗi chiều trong $k$ chiều ẩn đại diện cho một **thuộc tính ẩn** mà SVD **tự khai phá** từ dữ liệu:

```
Giả sử k = 4 chiều ẩn:

Chiều 1: "Hài kịch / Giải trí"    ← SVD phát hiện nhóm user cùng xem video hài
Chiều 2: "Nấu ăn / Ẩm thực"      ← SVD phát hiện nhóm user cùng xem video cooking  
Chiều 3: "Nhạc / Dance"           ← SVD phát hiện nhóm user cùng xem video nhạc
Chiều 4: "Thể thao / Fitness"     ← SVD phát hiện nhóm user cùng xem video gym

Vector User A = [0.9, 0.1, 0.3, 0.0]
→ User A rất thích hài kịch, hơi thích nhạc, không quan tâm thể thao.

Vector Video X = [0.8, 0.0, 0.5, 0.0]
→ Video X là video hài kịch có nhạc nền.

Score(A, X) = 0.9×0.8 + 0.1×0.0 + 0.3×0.5 + 0.0×0.0 = 0.72 + 0 + 0.15 + 0 = 0.87
→ Điểm rất cao → Gợi ý Video X cho User A! ✅
```

> **Lưu ý quan trọng:** SVD **không biết** chiều 1 là "hài kịch" hay chiều 2 là "nấu ăn". Nó chỉ tìm ra rằng **có tồn tại các nhóm đặc trưng ẩn** giúp giải thích hành vi xem video. Việc đặt tên cho các chiều ẩn là do con người diễn giải.

---

## 7. So sánh Traditional SVD vs FunkSVD

Có hai trường phái chính sử dụng SVD trong Recommendation System. Project này sử dụng **Traditional/Truncated SVD**.

### 7.1. Bảng so sánh chi tiết

| Tiêu chí | Traditional SVD (Truncated SVD) | FunkSVD (Gradient Descent SVD) |
|:---|:---|:---|
| **Phương pháp** | Phân rã ma trận chính xác bằng đại số tuyến tính | Học xấp xỉ bằng gradient descent (SGD) |
| **Đầu vào** | Ma trận **đầy đủ** (ô trống coi như 0) | Chỉ cần các **ô đã biết** (bỏ qua ô trống) |
| **Xử lý missing values** | Coi missing = 0 (phù hợp implicit feedback) | Chỉ tối ưu trên các rating đã biết |
| **Tốc độ** | Nhanh (1 lần phân rã, dùng thư viện tối ưu) | Chậm hơn (cần nhiều vòng lặp) |
| **Kết quả** | Chính xác theo nghĩa toán học | Xấp xỉ, phụ thuộc learning rate và epochs |
| **Library** | `sklearn.decomposition.TruncatedSVD` | `surprise.SVD`, hoặc tự implement |
| **Phù hợp với** | **Implicit feedback** (xem/chưa xem) | **Explicit feedback** (rating 1-5 sao) |

### 7.2. Tại sao project này chọn Traditional SVD?

1. **Dữ liệu KuaiRand là implicit feedback:** Ta chỉ biết user có xem video hay không (1/0), không có rating sao. Khi đó, "chưa xem" = 0 là giả định hợp lý.
2. **Tốc độ nhanh:** `TruncatedSVD` của sklearn sử dụng thuật toán randomized SVD rất hiệu quả, phù hợp cho grid search nhiều cấu hình.
3. **Đơn giản, ít hyper-parameter:** Chỉ cần tune `n_components` ($k$), không cần lo learning rate, regularization, epochs như FunkSVD.

### 7.3. FunkSVD hoạt động thế nào? (Để so sánh)

FunkSVD **không phân rã ma trận** mà **học trực tiếp** 2 ma trận $P$ (user factors) và $Q$ (item factors) bằng cách tối thiểu hóa sai số dự đoán:

$$\min_{P, Q} \sum_{(u,i) \in \text{observed}} \left( r_{ui} - \vec{p}_u \cdot \vec{q}_i \right)^2 + \lambda \left( \|\vec{p}_u\|^2 + \|\vec{q}_i\|^2 \right)$$

Trong đó:
- $r_{ui}$: rating thật của user $u$ cho item $i$.
- $\vec{p}_u \cdot \vec{q}_i$: dự đoán rating.
- $\lambda$: regularization để tránh overfitting.

FunkSVD cập nhật $P$ và $Q$ lặp đi lặp lại bằng **Stochastic Gradient Descent (SGD)**:

$$\vec{p}_u \leftarrow \vec{p}_u + \alpha \left( e_{ui} \cdot \vec{q}_i - \lambda \cdot \vec{p}_u \right)$$
$$\vec{q}_i \leftarrow \vec{q}_i + \alpha \left( e_{ui} \cdot \vec{p}_u - \lambda \cdot \vec{q}_i \right)$$

Trong đó $e_{ui} = r_{ui} - \vec{p}_u \cdot \vec{q}_i$ là sai số dự đoán, $\alpha$ là learning rate.

---

## 8. Áp dụng vào Project KuaiRand — Toàn bộ Pipeline

### 8.1. Tổng quan bộ dữ liệu

| Thành phần | File gốc | Kích thước | Vai trò |
|:---|:---|:---:|:---|
| Log tương tác (Giai đoạn 1) | `log_standard_4_08_to_4_21_pure.csv` | ~1.14 triệu dòng | Phần lớn dữ liệu Train |
| Log tương tác (Giai đoạn 2) | `log_standard_4_22_to_5_08_pure.csv` | ~295 nghìn dòng | Train + tách Test |
| Đặc trưng User | `user_features_pure.csv` | ~27,285 users | Context cho mô hình phức tạp |
| Đặc trưng Video | `video_features_basic_pure.csv` | ~7,583 videos | Metadata phân tích |

### 8.2. Pipeline xử lý dữ liệu (preprocessing.py)

```
Dữ liệu thô CSV
     │
     ▼
┌─────────────────────────────────┐
│ 1. load_data()                  │ Nối 2 file CSV lại thành 1 DataFrame
│    Kết quả: ~1.43 triệu dòng   │
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│ 2. filter_sparse_entities()     │ Loại bỏ user có < 4 tương tác
│    Loại bỏ user/video hiếm     │ Loại bỏ video có < 5 tương tác
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│ 3. compute_interaction_signal() │ interaction = log(1 + play_time_ms)
│    Tính điểm tương tác          │ (Nếu play_time = 0 → score = 0)
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│ 4. temporal_leave_one_out()     │ Sắp xếp theo time_ms
│    Chia Train/Test              │ Tách tương tác CUỐI CÙNG mỗi user → Test
│                                 │ Phần còn lại → Train
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│ 5. build_mappings()             │ user_id gốc → index 0,1,2,...
│    Ánh xạ ID                    │ video_id gốc → index 0,1,2,...
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│ 6. build_sparse_matrix()        │ Tạo ma trận thưa CSR
│    Tạo ma trận                  │ Kích thước: n_users × n_items
│                                 │ Giá trị: log(1 + play_time_ms)
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│ 7. build_test_ground_truth()    │ Chỉ giữ test interactions có
│    Tạo đáp án test              │ play_time >= 3000ms (3 giây)
│                                 │ Output: {user_index: item_index}
└────────────┬────────────────────┘
             │
             ▼
   Lưu ra 4 file artifacts:
   ├── train_matrix.npz
   ├── user_map.json
   ├── item_map.json
   └── test_ground_truth.json
```

### 8.3. Minh họa chia Train/Test (Temporal Leave-One-Out)

```
Trục thời gian ──────────────────────────────────────────────────────►

User A:  [Video 1] → [Video 2] → [Video 3] → [Video 4] → [Video 5]
         |══════════════ TẬP TRAIN ═══════════════|      |═ TEST ═|

User B:  [Video 9] → [Video 3] → [Video 7]
         |═══ TẬP TRAIN ════|      |═ TEST ═|

User C:  [Video 2] → [Video 6] → [Video 1] → [Video 8]
         |══════════ TẬP TRAIN ══════════|      |═ TEST ═|
```

Mỗi user lấy đúng **1 tương tác cuối cùng** (mới nhất) làm test, phần còn lại làm train.

### 8.4. Pipeline SVD trong project (từ preprocessing đến gợi ý)

```
train_matrix.npz                    test_ground_truth.json
       │                                     │
       ▼                                     │
┌──────────────────┐                          │
│ _preprocess()    │                          │
│ ① Nhị phân hóa  │ 1 = đã xem, 0 = chưa    │
│ ② Áp dụng IDF   │ Giảm trọng video hot     │
│ ③ Chuẩn hóa L2  │ Cân bằng user nặng/nhẹ   │
└────────┬─────────┘                          │
         │                                    │
         ▼                                    │
┌──────────────────┐                          │
│ train()          │                          │
│ TruncatedSVD     │ Phân rã: X ≈ U · Vt     │
│ n_components=k   │ U: vector user (M × k)   │
│                  │ Vt: vector video (k × N)  │
└────────┬─────────┘                          │
         │                                    │
         ▼                                    │
┌──────────────────┐                          │
│ predict()        │                          │
│ ① Score = U × Vt │ Tính điểm mọi cặp u-v   │
│ ② Mask đã xem   │ Loại video đã xem        │
│ ③ Top-K ranking  │ Chọn K video điểm cao    │
└────────┬─────────┘                          │
         │                                    │
         ▼                                    ▼
┌──────────────────────────────────────────────────┐
│ Đánh giá (Evaluation)                            │
│ So sánh Top-K gợi ý với đáp án test              │
│ → Recall@K, NDCG@K, HitRate@K, MAP@K             │
└──────────────────────────────────────────────────┘
```

---

## 9. Giải thích chi tiết từng hàm trong svd.py

### 9.1. Cấu trúc dữ liệu `SVDModel`

```python
@dataclass
class SVDModel:
    train_matrix: sp.csr_matrix      # Ma trận tương tác gốc (để mask video đã xem)
    U: np.ndarray                    # (n_users, k) – vector gu user ĐÃ GỘP Σ
    Vt: np.ndarray                   # (k, n_items) – vector đặc tính video
    item_popularity: np.ndarray      # Số lượt xem của từng video (để phạt popularity)
```

> **Lưu ý:** `U` ở đây thực chất là $U_k \cdot \Sigma_k$ (đã gộp singular values vào), nên khi nhân `U @ Vt` sẽ ra trực tiếp ma trận điểm dự đoán.

---

### 9.2. Hàm `_preprocess` — Tiền xử lý ma trận

Hàm này biến đổi ma trận tương tác thô thành dạng phù hợp cho SVD phân rã. Gồm 3 bước:

#### Bước 1: Nhị phân hóa (Binarize)

```python
x.data = np.ones_like(x.data, dtype=np.float32)
```

**Trước:** Ma trận chứa giá trị `log(1 + play_time_ms)` (ví dụ: 3.5, 7.2, 0, 5.1, ...)

**Sau:** Ma trận chỉ chứa giá trị `1` (đã xem) hoặc `0` (chưa xem).

**Tại sao phải làm vậy?**

Trong hệ thống video ngắn, thời gian xem **phụ thuộc rất nhiều vào độ dài gốc** của video:
- Video dài 60 giây → xem hết = `play_time = 60000ms` → $\log(1+60000) = 11.0$
- Video ngắn 5 giây → xem hết = `play_time = 5000ms` → $\log(1+5000) = 8.5$

Cả hai trường hợp đều là user **rất thích** video đó, nhưng nếu giữ nguyên giá trị, SVD sẽ nghĩ user thích video 60 giây **gấp 1.3 lần** video 5 giây, điều này **sai**.

> **Kết luận:** Nhị phân hóa giúp SVD tập trung vào **hành vi click/xem** (có/không) thay vì bị nhiễu bởi độ dài video.

#### Bước 2: Trọng số IDF (Inverse Document Frequency)

```python
item_freq = np.array((x > 0).sum(axis=0)).flatten()   # Đếm bao nhiêu user xem mỗi video
idf = np.log1p(x.shape[0] / (item_freq + 1.0))        # Tính trọng số IDF
x = x.dot(diags(idf))                                  # Nhân trọng số vào từng cột (video)
```

**Công thức IDF:**

$$\text{IDF}(\text{video}_j) = \ln\left(1 + \frac{M}{\text{df}(j) + 1}\right)$$

Trong đó:
- $M$ = tổng số user (27,000)
- $\text{df}(j)$ = số user đã xem video $j$ (document frequency)

**Ví dụ cụ thể:**

| Video | Số người xem (df) | IDF | Ý nghĩa |
|:---|:---:|:---:|:---|
| Video viral (100K views) | 20,000 | $\ln(1 + \frac{27000}{20001}) \approx 0.88$ | **Trọng số thấp** — ai cũng xem, không phản ánh gu cá nhân |
| Video ngách (50 views) | 50 | $\ln(1 + \frac{27000}{51}) \approx 6.27$ | **Trọng số cao** — ít người xem, phản ánh gu riêng biệt |

> **Tại sao cần IDF?** Kỹ thuật này mượn từ lĩnh vực **Information Retrieval** (tìm kiếm văn bản). Giống như từ "the" xuất hiện trong mọi văn bản nên không có giá trị phân biệt, video viral mà ai cũng xem cũng không giúp phân biệt sở thích user. IDF ép SVD phải tìm gu cá nhân thông qua các **video ngách**.

#### Bước 3: Chuẩn hóa L2 theo hàng (Row Normalization)

```python
x = normalize(x, norm="l2", axis=1)
```

**Công thức:** Mỗi vector user $\vec{u}$ được chia cho độ dài (norm) của nó:

$$\vec{u}_{\text{normalized}} = \frac{\vec{u}}{\|\vec{u}\|_2} = \frac{\vec{u}}{\sqrt{\sum_{j} u_j^2}}$$

**Tại sao cần chuẩn hóa?**

Nếu không chuẩn hóa:
- User A xem **500 video** → vector dài, ảnh hưởng lớn đến SVD.
- User B xem **10 video** → vector ngắn, bị SVD "bỏ qua".

Sau khi chuẩn hóa, mọi vector user đều có **độ dài = 1**, SVD đối xử **công bằng** với mọi user bất kể họ xem nhiều hay ít.

---

### 9.3. Hàm `train` — Huấn luyện mô hình

```python
def train(interactions, n_components=100, random_state=42, 
          use_idf=True, normalize_rows=True) -> SVDModel:
```

**Các bước:**

1. **Chuyển đổi định dạng:** Đảm bảo ma trận ở dạng CSR (Compressed Sparse Row) cho hiệu quả tính toán.

2. **Tiền xử lý:** Gọi `_preprocess()` để nhị phân hóa + IDF + L2 normalize.

3. **Phân rã SVD:**
   ```python
   svd = TruncatedSVD(n_components=n_components, random_state=random_state)
   U = svd.fit_transform(x_prep)    # U đã gộp Σ → kích thước (n_users, k)
   Vt = svd.components_             # Kích thước (k, n_items)
   ```
   
   `TruncatedSVD` của sklearn sử dụng thuật toán **Randomized SVD** (Halko et al., 2011) — một phương pháp xấp xỉ nhanh phù hợp cho ma trận thưa lớn.

4. **Tính item popularity:**
   ```python
   item_popularity = np.bincount(x.indices, minlength=x.shape[1])
   ```
   Đếm số lượt tương tác của mỗi video, lưu lại để dùng cho bước phạt popularity khi predict.

**Tham số quan trọng nhất: `n_components` ($k$)**

| Giá trị $k$ | Đặc điểm | Rủi ro |
|:---:|:---|:---|
| Quá nhỏ ($k < 30$) | Model quá đơn giản, không học đủ pattern | **Underfitting** — gợi ý không chính xác |
| Vừa phải ($k = 50-200$) | Cân bằng giữa độ phức tạp và khả năng tổng quát | **Điểm ngọt** — thường cho kết quả tốt nhất |
| Quá lớn ($k > 300$) | Model quá phức tạp, "nhớ" cả nhiễu trong dữ liệu | **Overfitting** — tốt trên Train, tệ trên Test |

> Trong project này, grid search thử $k \in \{50, 100, 150, 200, 250, 300\}$ để tìm giá trị tối ưu.

---

### 9.4. Hàm `predict` — Dự đoán và Xếp hạng

```python
def predict(model, user_ids=None, k=10, popularity_penalty_gamma=0.0) -> pd.DataFrame:
```

**Các bước chi tiết:**

#### Bước 1: Tính điểm gợi ý bằng phép nhân ma trận

```python
scores = U_sub @ model.Vt    # (n_query_users, n_items)
```

Phép nhân ma trận này tính **đồng thời** điểm tương thích giữa **tất cả query users** với **tất cả videos**:

$$\text{Scores}_{u,v} = \sum_{d=1}^{k} U_{u,d} \times V^T_{d,v}$$

Ví dụ: Nếu có 1000 users cần gợi ý và 7500 videos, phép nhân tạo ra ma trận $1000 \times 7500$ = 7.5 triệu điểm số chỉ trong 1 lần tính.

#### Bước 2: Phạt Popularity (tùy chọn)

```python
if popularity_penalty_gamma > 0.0:
    pop_penalty = np.power(np.log1p(item_popularity + 1.0), popularity_penalty_gamma)
    scores = scores / pop_penalty
```

**Công thức phạt:**

$$\text{Score}_{\text{penalized}}(u, v) = \frac{\text{Score}(u, v)}{\left[\ln(1 + \text{pop}(v) + 1)\right]^{\gamma}}$$

Trong đó $\text{pop}(v)$ là số lượt xem của video $v$, $\gamma$ là hệ số phạt.

- $\gamma = 0$: Không phạt (mặc định trong project này).
- $\gamma > 0$: Video càng phổ biến → mẫu số càng lớn → điểm bị kéo xuống → tăng độ đa dạng (diversity) trong gợi ý.

#### Bước 3: Loại bỏ video đã xem (Masking)

```python
seen_mask = x[user_ids].toarray().astype(bool)
scores[seen_mask] = -np.inf
```

Gán điểm $= -\infty$ cho tất cả video mà user **đã xem trong tập Train**. Điều này đảm bảo mô hình **không bao giờ gợi ý lại** video cũ.

> **Tại sao cần mask?** Nếu không mask, các video user đã xem (có tương tác = 1 trong train) sẽ luôn có điểm dự đoán rất cao (vì SVD học rằng user "thích" chúng), dẫn đến danh sách gợi ý toàn video cũ — vô nghĩa!

#### Bước 4: Chọn Top-K video bằng `argpartition`

```python
top_idx = np.argpartition(row_scores, -cand)[-cand:]    # Lấy K index có score lớn nhất
top_idx = top_idx[np.argsort(-row_scores[top_idx])]      # Sắp xếp giảm dần
```

**Tại sao dùng `argpartition` thay vì `argsort`?**

- `argsort`: Sắp xếp **toàn bộ** 7500 video → $O(N \log N)$.
- `argpartition`: Chỉ tìm **Top-K lớn nhất** mà không sắp xếp phần còn lại → $O(N)$.

Khi chỉ cần Top-100 trong 7500 video, `argpartition` nhanh hơn **rất nhiều**.

#### Bước 5: Tạo DataFrame kết quả

```python
rec_rows.append({
    "user_id": int(u),        # ID user
    "video_id": int(item_idx),# ID video được gợi ý
    "score": score,           # Điểm tương thích dự đoán
    "rank": rank,             # Thứ hạng (1 = gợi ý mạnh nhất)
})
```

---

## 10. Ví dụ Minh họa Trực quan

### 10.1. Dữ liệu giả lập

Giả sử hệ thống có **3 Users** và **5 Videos** với $k = 2$ chiều ẩn.

**Ma trận tương tác ban đầu (đã nhị phân hóa):**

```
              Video 0   Video 1   Video 2   Video 3   Video 4
              (Hài TT) (Nấu canh) (Hài GĐ) (Bánh ngọt) (Gym)
User 0          1         0         1         0         0
User 1          0         1         0         1         0
User 2          1         0         1         0         1
```

### 10.2. Sau khi SVD phân rã (k=2)

**Ma trận User $U$ (3×2) — đã gộp $\Sigma$:**

| User | Chiều 1 ("Hài kịch") | Chiều 2 ("Ẩm thực") |
|:---:|:---:|:---:|
| User 0 | **0.90** | 0.10 |
| User 1 | 0.10 | **0.85** |
| User 2 | **0.50** | **0.50** |

**Ma trận Video $V^T$ (2×5):**

| Chiều ẩn | Video 0 (Hài TT) | Video 1 (Nấu canh) | Video 2 (Hài GĐ) | Video 3 (Bánh ngọt) | Video 4 (Gym) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Chiều 1 | **0.95** | 0.02 | **0.80** | 0.05 | 0.40 |
| Chiều 2 | 0.05 | **0.90** | 0.30 | **0.95** | 0.35 |

### 10.3. Tính điểm gợi ý cho User 0

User 0 có vector gu: $[0.90, 0.10]$ (rất thích hài kịch, ít quan tâm ẩm thực)

| Video | Công thức | Điểm | Đã xem? | Gợi ý? |
|:---|:---|:---:|:---:|:---:|
| Video 0 (Hài TT) | $0.90 \times 0.95 + 0.10 \times 0.05$ | **0.860** | ✅ Đã xem | ❌ Bị mask |
| Video 1 (Nấu canh) | $0.90 \times 0.02 + 0.10 \times 0.90$ | **0.108** | Chưa xem | Rank 4 |
| Video 2 (Hài GĐ) | $0.90 \times 0.80 + 0.10 \times 0.30$ | **0.750** | ✅ Đã xem | ❌ Bị mask |
| Video 3 (Bánh ngọt) | $0.90 \times 0.05 + 0.10 \times 0.95$ | **0.140** | Chưa xem | Rank 3 |
| Video 4 (Gym) | $0.90 \times 0.40 + 0.10 \times 0.35$ | **0.395** | Chưa xem | **Rank 1** ✅ |

**Kết quả gợi ý cho User 0 (Top-3):**

| Rank | Video | Điểm | Giải thích |
|:---:|:---|:---:|:---|
| 1 | Video 4 (Gym) | 0.395 | Mặc dù User 0 chưa xem gym, nhưng chiều "Hài kịch" có overlap nhẹ với gym |
| 2 | Video 3 (Bánh ngọt) | 0.140 | Ít liên quan đến gu hài kịch |
| 3 | Video 1 (Nấu canh) | 0.108 | Ít liên quan nhất |

### 10.4. Đánh giá kết quả

Giả sử trong tập test, User 0 **thực sự xem Video 4** (Gym) → đáp án ground truth: `{0: 4}`.

- **Recall@1:** Video 4 nằm ở Rank 1 trong Top-1 → **Hit!** → Recall@1 = 1.0 ✅
- **NDCG@3:** Video 4 ở vị trí rank = 1 → $\text{NDCG} = \frac{1}{\log_2(1+1)} = \frac{1}{1} = 1.0$ ✅

---

## 11. Quy trình Chạy và Đánh giá Mô hình

### 11.1. Các bước chạy

```bash
# Bước 1: Tiền xử lý dữ liệu (chạy 1 lần)
python experiments/preprocessing.py

# Bước 2: Chạy mô hình SVD
python experiments/run_svd.py

# Bước 3: Đánh giá và so sánh các mô hình
python evaluation/metrics.py
```

### 11.2. Hyper-parameter Grid Search

File `run_svd.py` hỗ trợ grid search qua các giá trị `n_components`:

| Tham số | Giá trị thử | Ý nghĩa |
|:---|:---|:---|
| `n_components` | [50, 100, 150, 200, 250, 300] | Số chiều đặc trưng ẩn $k$ |
| `use_idf` | True (cố định) | Luôn áp dụng IDF weighting |
| `normalize_rows` | True (cố định) | Luôn chuẩn hóa L2 |
| `random_state` | 42 (cố định) | Seed cho reproducibility |
| `popularity_penalty_gamma` | 0.0 (cố định) | Không phạt popularity |

### 11.3. Các chỉ số đánh giá (Evaluation Metrics)

Với phương pháp Leave-One-Out (mỗi user 1 đáp án test), các chỉ số được tính như sau:

#### Recall@K

$$\text{Recall@K} = \frac{1}{|U|} \sum_{u \in U} \mathbb{1}\left[\text{item đáp án} \in \text{Top-K gợi ý}\right]$$

- Nếu video đáp án nằm trong Top-K → Hit = 1.
- Nếu không → Hit = 0.
- Lấy trung bình tất cả users.

> **Ý nghĩa:** "Trong Top-K gợi ý, bao nhiêu phần trăm user được gợi ý đúng?"

#### NDCG@K (Normalized Discounted Cumulative Gain)

$$\text{NDCG@K} = \frac{1}{|U|} \sum_{u \in U} \frac{1}{\log_2(\text{rank}_u + 1)}$$

(nếu item đáp án ở vị trí $\text{rank}_u$ trong Top-K, ngược lại = 0)

| Rank | Điểm NDCG | Ý nghĩa |
|:---:|:---:|:---|
| 1 | $1/\log_2(2) = 1.000$ | Gợi ý đúng ngay vị trí đầu tiên (hoàn hảo!) |
| 2 | $1/\log_2(3) = 0.631$ | Đúng ở vị trí 2 (tốt) |
| 5 | $1/\log_2(6) = 0.387$ | Đúng ở vị trí 5 (chấp nhận được) |
| 10 | $1/\log_2(11) = 0.289$ | Đúng ở vị trí 10 (khá xa) |
| Không trúng | $0.000$ | Không gợi ý đúng trong Top-K |

> **Ý nghĩa:** Không chỉ kiểm tra "có gợi ý đúng không" mà còn kiểm tra "gợi ý đúng **ở vị trí nào**". Video đúng ở Rank 1 có giá trị hơn nhiều so với ở Rank 100.

#### MAP@K (Mean Average Precision) / MRR@K (Mean Reciprocal Rank)

Với Leave-One-Out (1 đáp án/user), MAP@K = MRR@K:

$$\text{MAP@K} = \frac{1}{|U|} \sum_{u \in U} \frac{1}{\text{rank}_u}$$

(nếu item đáp án ở vị trí $\text{rank}_u$ trong Top-K, ngược lại = 0)

| Rank | Điểm MAP/MRR | So sánh NDCG |
|:---:|:---:|:---:|
| 1 | $1/1 = 1.000$ | 1.000 |
| 2 | $1/2 = 0.500$ | 0.631 |
| 5 | $1/5 = 0.200$ | 0.387 |
| 10 | $1/10 = 0.100$ | 0.289 |

> **Khác biệt MAP vs NDCG:** MAP phạt nặng hơn khi rank tăng ($1/\text{rank}$ giảm nhanh hơn $1/\log_2(\text{rank}+1)$). Cả hai đều đo "chất lượng xếp hạng", nhưng NDCG "khoan dung" hơn với các vị trí xa.

#### HitRate@K

$$\text{HitRate@K} = \frac{\text{Số users có item đáp án trong Top-K}}{\text{Tổng số users}}$$

Với Leave-One-Out, HitRate@K **giống hệt** Recall@K.

#### Item Coverage@K

$$\text{Coverage@K} = \left| \bigcup_{u \in U} R_u(K) \right|$$

Đếm **tổng số video unique** xuất hiện trong danh sách gợi ý Top-K của **tất cả users**.

> **Ý nghĩa:** Mô hình có đa dạng hay không? Nếu Coverage thấp, mô hình cứ gợi ý đi gợi ý lại cùng vài video hot cho tất cả mọi người.

---

## 12. Tóm tắt toàn bộ

### Tổng kết SVD trong 1 đoạn văn

SVD (Singular Value Decomposition) là phép phân rã ma trận $X = U \Sigma V^T$ giúp nén thông tin từ ma trận tương tác User-Video khổng lồ (27K × 7.5K) thành 2 ma trận nhỏ: **vector gu user** ($U$, 27K × 100) và **vector đặc tính video** ($V^T$, 100 × 7.5K). Mỗi user và mỗi video được biểu diễn bằng một vector trong **không gian ẩn 100 chiều**, trong đó mỗi chiều đại diện cho một thuộc tính ẩn (ví dụ: mức độ hài hước, mức độ âm nhạc, v.v.) mà SVD tự khai phá từ dữ liệu. Điểm gợi ý giữa user và video được tính bằng **tích vô hướng** của 2 vector tương ứng — vector càng "cùng hướng" thì điểm càng cao, nghĩa là user càng có khả năng thích video đó.

### Bảng tổng kết các khái niệm

| Khái niệm | Giải thích ngắn | Trong code |
|:---|:---|:---|
| $X$ (Ma trận tương tác) | Bảng User × Video, 1=đã xem, 0=chưa | `train_matrix.npz` |
| $U$ (User factors) | Vector gu của mỗi user trong không gian ẩn | `model.U` |
| $V^T$ (Item factors) | Vector đặc tính của mỗi video trong không gian ẩn | `model.Vt` |
| $k$ (n_components) | Số chiều ẩn (50-300) | `n_components` |
| Truncated SVD | Chỉ giữ $k$ chiều quan trọng nhất, bỏ nhiễu | `TruncatedSVD(n_components=k)` |
| IDF weighting | Giảm trọng video phổ biến, tăng trọng video ngách | `_preprocess(use_idf=True)` |
| L2 normalize | Cân bằng user nặng/nhẹ | `_preprocess(normalize_rows=True)` |
| Dot product | Tích vô hướng = điểm tương thích user-video | `U_sub @ Vt` |
| Masking | Loại video đã xem khỏi danh sách gợi ý | `scores[seen_mask] = -inf` |
| Top-K | Chọn K video điểm cao nhất để gợi ý | `np.argpartition` |
