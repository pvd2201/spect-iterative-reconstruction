# Nguyên lý các thuật toán tái tạo

🌐 **Tiếng Việt** | [English](algorithms.md)

Tài liệu này tóm tắt mô hình toán học và các thuật toán được cài đặt trong gói [`spect_recon`](../spect_recon/). Mỗi mục đều ghi rõ hàm tương ứng trong code.

**Mục lục**
1. [Mô hình rời rạc của bài toán tái tạo](#1-mô-hình-rời-rạc-của-bài-toán-tái-tạo)
2. [Mô phỏng dữ liệu chiếu và nhiễu Poisson](#2-mô-phỏng-dữ-liệu-chiếu-và-nhiễu-poisson)
3. [FBP – chiếu ngược có lọc](#3-fbp--chiếu-ngược-có-lọc)
4. [MLEM](#4-mlem)
5. [OSEM](#5-osem)
6. [MAP-EM và tiên nghiệm gốc trung vị (MRP)](#6-map-em-và-tiên-nghiệm-gốc-trung-vị-mrp)
7. [OSEM-MRP](#7-osem-mrp)
8. [Đánh giá chất lượng ảnh](#8-đánh-giá-chất-lượng-ảnh)
9. [Giới hạn của mô hình](#9-giới-hạn-của-mô-hình)
10. [Tài liệu tham khảo](#10-tài-liệu-tham-khảo)

---

## 1. Mô hình rời rạc của bài toán tái tạo

Ảnh phân bố hoạt độ gồm $J$ pixel được biểu diễn bằng vector $f = [f_1, \dots, f_J]^T$. Dữ liệu chiếu gồm $I$ bin được biểu diễn bằng vector $g = [g_1, \dots, g_I]^T$. Quan hệ giữa ảnh và dữ liệu chiếu được mô tả bằng ma trận hệ thống $A$, trong đó $a_{ij}$ là xác suất để photon phát ra từ pixel $j$ được ghi nhận ở bin $i$:

$$\bar g_i = \sum_{j=1}^{J} a_{ij} f_j + r_i \qquad (\bar g = A f + r)$$

$\bar g_i$ là số đếm kỳ vọng. $r_i$ là thành phần nền (tán xạ, phông); trong mô phỏng lý tưởng thì $r_i = 0$.

Trong code, ma trận $A$ **không được xây dựng tường minh** mà được thay bằng các toán tử:

| Phép toán | Ý nghĩa | Hàm |
|---|---|---|
| $A f$ | Chiếu thuận = biến đổi Radon | `forward_project` |
| $A^T y$ | Chiếu ngược không lọc | `back_project` |
| $s = A^T \mathbf 1$ | Bản đồ độ nhạy | `sensitivity_map` |

Bản đồ độ nhạy $s_j = \sum_i a_{ij}$ cho biết pixel $j$ được hệ thống "nhìn thấy" nhiều hay ít. Nó dùng để chuẩn hóa ảnh sau bước chiếu ngược.

**Biến đổi Radon.** Với góc $\theta$ và vị trí $s$ trên detector:

$$p(s, \theta) = \int_{-\infty}^{+\infty} f(s\cos\theta - u\sin\theta,\; s\sin\theta + u\cos\theta)\, du$$

Repo dùng 180 góc chiếu, từ 0° đến 179° (`THETA`).

## 2. Mô phỏng dữ liệu chiếu và nhiễu Poisson

Hàm `simulate_measurement(image, counts, seed)` thực hiện bốn bước:

1. Tính sinogram lý tưởng $p = \mathcal{R} f$.
2. Chuẩn hóa thành bản đồ xác suất $p_i / \sum_k p_k$, rồi nhân với tổng số đếm `counts` để được số đếm kỳ vọng ở mỗi bin.
3. Lấy mẫu độc lập ở mỗi bin: $g_i \sim \text{Poisson}(\text{counts} \cdot p_i / \sum_k p_k)$.
4. Nhân lại với $\sum_k p_k / \text{counts}$ để đưa về thang cường độ ban đầu. Bước này giữ nguyên mức thăng giáng tương đối.

Số đếm càng thấp thì nhiễu tương đối càng lớn, vì $\sigma/\mu = 1/\sqrt{\mu}$. Các notebook khảo sát bốn mức số đếm: $5\cdot10^5,\ 10^6,\ 5\cdot10^6,\ 10^7$.

## 3. FBP – chiếu ngược có lọc

FBP lọc từng hình chiếu bằng bộ lọc dốc (ramp), rồi chiếu ngược:

$$f_{\text{FBP}} = \mathcal{R}^{\#}\big(\mathcal{F}^{-1}[\,|\omega|\, \mathcal{F}[p]\,]\big)$$

Phương pháp này nhanh và không lặp, nhưng không mô hình hóa tính chất Poisson của dữ liệu. Vì vậy ở số đếm thấp, ảnh FBP rất nhiễu và có nhiều vệt. Hàm: `fbp`.

## 4. MLEM

**Hàm hợp lý.** Với giả thiết các bin độc lập và tuân theo phân bố Poisson:

$$L(f) = \ln P(g \mid f) = \sum_{i=1}^{I} \big[\, g_i \ln \bar g_i - \bar g_i - \ln g_i! \,\big]$$

MLEM tìm $\hat f = \arg\max_f L(f)$ bằng thuật toán Expectation–Maximization. Bước E phân bổ lại số đếm đo được cho các pixel theo tỉ lệ đóng góp của chúng. Bước M cực đại hóa kỳ vọng của hàm hợp lý đầy đủ. Hai bước này cho công thức cập nhật nhân tính:

$$f_j^{(k+1)} = \frac{f_j^{(k)}}{\sum_i a_{ij}} \sum_i a_{ij} \frac{g_i}{\sum_{j'} a_{ij'} f_{j'}^{(k)}}
\qquad\Longleftrightarrow\qquad
f^{(k+1)} = \frac{f^{(k)}}{A^T \mathbf 1}\; A^T\!\left[\frac{g}{A f^{(k)}}\right]$$

```mermaid
flowchart LR
    A["Ảnh ước lượng f(k)"] --> B["Chiếu thuận A·f"]
    B --> C["Tỉ số g / A·f"]
    C --> D["Chiếu ngược Aᵀ"]
    D --> E["Chia cho độ nhạy Aᵀ1"]
    E --> F["Nhân với f(k) → f(k+1)"]
    F --> A
```

Tính chất của MLEM:
- Ảnh luôn không âm, và tổng số đếm được bảo toàn.
- Log-likelihood tăng đơn điệu qua các vòng lặp.
- Với dữ liệu nhiễu, RMSE so với ảnh gốc **giảm rồi tăng trở lại**. Nguyên nhân là khi lặp nhiều, thuật toán bắt đầu "khớp nhiễu". Vì vậy cần dừng sớm, và trong mô phỏng thì vòng lặp tốt nhất được chọn theo RMSE nhỏ nhất.

Ảnh khởi tạo là $f^{(0)} = \mathbf 1$. Hàm: `mlem`. Trong code có một hằng số nhỏ $\varepsilon = 10^{-6}$ để tránh chia cho 0, và ảnh được giữ $\ge \varepsilon$.

## 5. OSEM

OSEM (Hudson & Larkin, 1994) chia tập góc chiếu thành $S$ tập con không chồng lấn $S_1, \dots, S_S$. Repo dùng cách chia xen kẽ: tập con thứ $r$ gồm các góc $\{r, r+S, r+2S, \dots\}$ (`make_subsets`). Ảnh được cập nhật lần lượt theo từng tập con:

$$f^{(k, r)} = \frac{f^{(k, r-1)}}{A_{S_r}^T \mathbf 1}\; A_{S_r}^T\!\left[\frac{g_{S_r}}{A_{S_r} f^{(k, r-1)}}\right],
\qquad r = 1, \dots, S$$

Mỗi vòng lặp OSEM gồm $S$ lần cập nhật ảnh, nhưng chi phí tính toán xấp xỉ một vòng MLEM. Nhờ đó OSEM hội tụ nhanh hơn khoảng $S$ lần. Đánh đổi là khi $S$ quá lớn, mỗi tập con có quá ít góc chiếu, và ảnh nhiễu hơn.

## 6. MAP-EM và tiên nghiệm gốc trung vị (MRP)

**MAP.** Theo định lý Bayes, bài toán được đưa thông tin tiên nghiệm $P(f) \propto e^{-\beta U(f)}$ (phân bố Gibbs) để cực đại hóa xác suất hậu nghiệm:

$$\Phi(f) = \ln P(g \mid f) - \beta\, U(f)$$

**One-Step-Late (Green, 1990).** Đạo hàm của $U$ được tính tại ảnh của vòng lặp trước:

$$f_j^{(k+1)} = \frac{f_j^{(k)}}{\sum_i a_{ij} + \beta \,\dfrac{\partial U(f)}{\partial f_j}\Big|_{f = f^{(k)}}} \sum_i a_{ij}\frac{g_i}{\sum_{j'} a_{ij'} f_{j'}^{(k)}}$$

**MRP (Alenius & Ruotsalainen, 1997).** Phương pháp này giả thiết ảnh thật **đơn điệu cục bộ**. Nghĩa là trong một lân cận nhỏ, ảnh thật gần với trung vị của chính nó. Thành phần đạo hàm được thay bằng độ lệch tương đối so với trung vị:

$$\frac{\partial U}{\partial f_j} \;\to\; \frac{f_j^{(k)} - M_j}{M_j}, \qquad M_j = \operatorname{median}\{ f_l^{(k)} : l \in \mathcal N_j \}$$

với $\mathcal N_j$ là cửa sổ $w \times w$ quanh pixel $j$. Kết quả là ảnh cập nhật MLEM được **chia cho một hệ số phạt**:

$$\boxed{\; f_j^{(k+1)} = \frac{f_{j,\text{MLEM}}^{(k+1)}}{1 + \beta \,\dfrac{f_j^{(k)} - M_j}{M_j}} \;}$$

Các hàm: `map_mrp`, `mrp_penalty`.

Cách hiểu trực quan:
- Pixel cao hơn trung vị lân cận (thường là nhiễu dạng đốm) bị **giảm**. Pixel thấp hơn trung vị thì được **tăng**.
- Biên và các vùng đủ lớn để "sống sót" qua bộ lọc trung vị thì hầu như không bị phạt. Vì vậy MRP phân biệt tín hiệu với nhiễu theo **kích thước không gian**, chứ không theo biên độ.
- Cửa sổ lớn (7 × 7) làm các cấu trúc nhỏ, như quả cầu 13 mm của NEMA, bị coi là nhiễu, nên bị thu nhỏ và giảm cường độ.
- β lớn làm ảnh mịn hơn nhưng dễ mất chi tiết. $\beta = 0$ chính là MLEM.

Tham số dùng trong đồ án là $w = 5$ và $\beta = 1{,}2$ (khảo sát ở notebook 04). Khác với MLEM, RMSE của MAP-MRP **ổn định** sau khi hội tụ, nên việc chọn thời điểm dừng ít quan trọng hơn.

## 7. OSEM-MRP

Theo Seret (1998), OSEM-MRP thực hiện một vòng OSEM qua đủ $S$ tập con, sau đó áp dụng hệ số phạt MRP **một lần**:

```
với mỗi vòng lặp k:
    với mỗi tập con r = 1..S:
        f ← f / (A_Srᵀ 1) · A_Srᵀ [ g_Sr / (A_Sr f) ]
    M ← median_filter(f, w × w)
    f ← f / (1 + β (f − M) / M)
```

Hàm: `osem_mrp`.

> **Lưu ý cài đặt.** Trong code, $M$ và $f$ ở hệ số phạt OSEM-MRP được tính từ ảnh **sau khi** đã cập nhật hết các tập con. Ở MAP-MRP, chúng được tính từ ảnh của vòng trước (đúng kiểu One-Step-Late). Repo giữ nguyên cách làm này để khớp với kết quả trong đồ án.

**Đo thời gian.** `ReconResult.time` tính từ lúc bắt đầu, gồm cả bước tính bản đồ độ nhạy và chia tập con, và **không** gồm thời gian tính RMSE/SSIM. Thời gian có tính cả phần này nằm ở `ReconResult.time_with_metrics`. SSIM trên ảnh 300 × 300 chỉ mất khoảng 4 ms, trong khi một vòng lặp mất khoảng 0,8 s, nên hai giá trị chênh nhau rất ít.

## 8. Đánh giá chất lượng ảnh

| Chỉ số | Công thức | Hàm |
|---|---|---|
| RMSE | $\sqrt{\frac1N \sum_n (x_n - y_n)^2}$, càng nhỏ càng tốt | `rmse` |
| SSIM | $\dfrac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}$, càng gần 1 càng tốt | `ssim` |
| Log-likelihood | $\sum_i [g_i \ln \bar g_i - \bar g_i]$ | `poisson_loglike` |
| Profile ngang | Cường độ dọc hàng giữa ảnh (có thể lấy trung bình vài hàng) | `line_profile` |
| Profile tròn | Cường độ dọc đường tròn bán kính 57,2 mm đi qua tâm 6 quả cầu NEMA | `circular_profile` |

Ảnh phantom được chuẩn hóa về [0, 1], nên SSIM dùng `data_range = 1`. Các profile được chuẩn hóa min–max theo chính nó để so sánh **hình dạng**.

## 9. Giới hạn của mô hình

- Mô hình chiếu là biến đổi Radon lý tưởng (2D, chùm song song). Mô hình chưa có suy giảm photon, tán xạ Compton, và đáp ứng phụ thuộc khoảng cách của collimator.
- RMSE và SSIM cần ảnh gốc, nên chỉ dùng được trong mô phỏng. Với dữ liệu thật, cần tiêu chí dừng hoặc chỉ số khác, chẳng hạn độ tương phản, mức nhiễu nền, hay khả năng phát hiện tổn thương.

## 10. Tài liệu tham khảo

1. L. A. Shepp, Y. Vardi, "Maximum Likelihood Reconstruction for Emission Tomography", *IEEE TMI*, 1(2), 113–122, 1982.
2. K. Lange, R. Carson, "EM reconstruction algorithms for emission and transmission tomography", *J. Comput. Assist. Tomogr.*, 8(2), 306–316, 1984.
3. H. M. Hudson, R. S. Larkin, "Accelerated Image Reconstruction Using Ordered Subsets of Projection Data", *IEEE TMI*, 13(4), 601–609, 1994.
4. P. J. Green, "Bayesian Reconstructions from Emission Tomography Data Using a Modified EM Algorithm", *IEEE TMI*, 9(1), 84–93, 1990.
5. S. Alenius, U. Ruotsalainen, "Bayesian image reconstruction for emission tomography based on median root prior", *Eur. J. Nucl. Med.*, 24(3), 258–265, 1997.
6. A. Seret, "Median root prior and ordered subsets in Bayesian image reconstruction of single-photon emission tomography", *Eur. J. Nucl. Med.*, 25(3), 215–219, 1998.
7. P. P. Bruyant, "Analytic and Iterative Reconstruction Algorithms in SPECT", *J. Nucl. Med.*, 43(10), 1343–1358, 2002.
8. NEMA NU 1-2018, *Performance Measurements of Gamma Cameras*, 2018.
