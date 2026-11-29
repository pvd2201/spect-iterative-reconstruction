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

## Bảng tra cứu: công thức → code

Mỗi công thức được đánh dấu trong code bằng một nhãn `[Eq. ...]`. Khi số dòng thay đổi, hãy tìm theo nhãn (Ctrl+F, hoặc `grep -n "\[Eq\." spect_recon/*.py`).

| Nhãn | Công thức | Đồ án | Vị trí code | Kiểm chứng (`tests/test_principles.py`) |
|---|---|---|---|---|
| `[Eq. RADON]` | $Af$ – biến đổi Radon | (9)–(10) | [projection.py:15-17](../spect_recon/projection.py#L15-L17) | |
| `[Eq. BACKPROJ]` | $A^T y$ – chiếu ngược không lọc | (10) | [projection.py:20-27](../spect_recon/projection.py#L20-L27) | `test_backprojector_is_adjoint_up_to_a_constant` |
| `[Eq. SENS]` | $s = A^T\mathbf 1$ | (7)–(8) | [projection.py:30-32](../spect_recon/projection.py#L30-L32) | |
| `[Eq. POISSON]` | $g_i \sim \text{Poisson}(\text{counts}\cdot p_i/\sum p)$ | (43) | [projection.py:35-51](../spect_recon/projection.py#L35-L51) | `test_poisson_noise_is_unbiased` |
| `[Eq. FBP]` | Chiếu ngược có lọc ramp (gọi `iradon` của thư viện) | – | [reconstruction.py:96-101](../spect_recon/reconstruction.py#L96-L101) | |
| `[Eq. LOGLIKE]` | $\sum_i [g_i\ln\bar g_i - \bar g_i]$ | (17) | [metrics.py:19-23](../spect_recon/metrics.py#L19-L23) | `test_mlem_loglikelihood_increases_monotonically` |
| `[Eq. MLEM]` | $f^{(k+1)} = \frac{f^{(k)}}{A^T\mathbf 1}A^T\big[\frac{g}{Af^{(k)}}\big]$ | (27), (44) | [reconstruction.py:130-132](../spect_recon/reconstruction.py#L130-L132) | `test_mlem_preserves_counts_and_positivity` |
| `[Eq. MRP]` | $P_j = 1 + \beta\frac{f_j - M_j}{M_j}$ | (40) | [reconstruction.py:104-113](../spect_recon/reconstruction.py#L104-L113) | `test_mrp_penalty_positive_for_beta_up_to_one`, `test_mrp_leaves_locally_monotonic_images_unchanged` |
| `[Eq. MAP-MRP]` | $f^{(k+1)} = f^{(k+1)}_{\text{MLEM}} / P(f^{(k)})$ | (41)–(42) | [reconstruction.py:134-137](../spect_recon/reconstruction.py#L134-L137) | `test_map_mrp_with_beta_zero_is_mlem` |
| `[Eq. SUBSETS]` | Tập con xen kẽ $\{r, r+S, \dots\}$ | (28)–(29) | [reconstruction.py:154-157](../spect_recon/reconstruction.py#L154-L157) | `test_subsets_partition_all_angles` |
| `[Eq. OSEM]` | $f^{(k,r)} = \frac{f^{(k,r-1)}}{A_{S_r}^T\mathbf 1}A_{S_r}^T\big[\frac{g_{S_r}}{A_{S_r}f^{(k,r-1)}}\big]$ | (33), (45) | [reconstruction.py:177-179](../spect_recon/reconstruction.py#L177-L179) | `test_osem_with_one_subset_is_mlem_and_map_mrp` |
| `[Eq. OSEM-MRP]` | $f^{(k+1)} = f^{(k,S)} / P(f^{(k)})$ | mục 2.4.5 | [reconstruction.py:175-183](../spect_recon/reconstruction.py#L175-L183) | `test_osem_with_one_subset_is_mlem_and_map_mrp` |
| `[Eq. RMSE]` | $\sqrt{\frac1N\sum(x-y)^2}$ | (11) | [metrics.py:8-10](../spect_recon/metrics.py#L8-L10) | |
| `[Eq. SSIM]` | SSIM (gọi hàm của scikit-image) | (12) | [metrics.py:13-16](../spect_recon/metrics.py#L13-L16) | |

Các hàm mà notebook gọi đến: `sr.mlem` → [reconstruction.py:144](../spect_recon/reconstruction.py#L144), `sr.map_mrp` → [149](../spect_recon/reconstruction.py#L149), `sr.osem_mrp` → [160](../spect_recon/reconstruction.py#L160). MLEM và MAP-MRP dùng chung vòng lặp `_em_iterations` ([122](../spect_recon/reconstruction.py#L122)).

**Phần tự viết và phần dùng thư viện.** Toàn bộ thuật toán lặp (MLEM, OSEM, MAP-MRP, OSEM-MRP), bản đồ độ nhạy, mô phỏng nhiễu, log-likelihood, RMSE và profile đều được viết trực tiếp theo công thức. Các phần sau dùng hàm thư viện:
- phép chiếu Radon (`skimage.transform.radon`);
- phép chiếu ngược không lọc (`iradon` với `filter_name=None`);
- bộ lọc trung vị (`scipy.ndimage.median_filter`);
- SSIM (`skimage.metrics.structural_similarity`);
- FBP (`iradon` với bộ lọc ramp). FBP chỉ là phương pháp tham chiếu.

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
flowchart TD
    G[/"Dữ liệu đo g"/] --> S["Tính độ nhạy s = Aᵀ1<br/>(một lần, trước vòng lặp)"]
    S --> I["Khởi tạo f(0) = 1, k = 0"]
    I --> F["Ảnh hiện tại f(k)"]
    F --> P["Chiếu thuận: ḡ = A f(k)"]
    P --> R["Tỉ số: g / ḡ"]
    R --> B["Chiếu ngược: c = Aᵀ[g / ḡ]"]
    B --> U["Cập nhật: f(k+1) = f(k) · c / s"]
    F -.->|"f(k)"| U
    U --> Q{"k + 1 < NITER ?"}
    Q -- Có --> K["k ← k + 1"]
    K --> F
    Q -- Không --> O[/"Kết quả: ảnh vòng cuối và<br/>ảnh tại vòng có RMSE nhỏ nhất"/]
```

Trong code, $\varepsilon = 10^{-6}$ được cộng vào mẫu số $\bar g$, và ảnh sau cập nhật được giữ $\ge \varepsilon$ (nhãn `[Eq. MLEM]`).

Tính chất của MLEM:
- Ảnh luôn không âm, và tổng số đếm được bảo toàn.
- Log-likelihood tăng đơn điệu qua các vòng lặp.
- Với dữ liệu nhiễu, RMSE so với ảnh gốc **giảm rồi tăng trở lại**. Nguyên nhân là khi lặp nhiều, thuật toán bắt đầu "khớp nhiễu". Vì vậy cần dừng sớm, và trong mô phỏng thì vòng lặp tốt nhất được chọn theo RMSE nhỏ nhất.

Ảnh khởi tạo là $f^{(0)} = \mathbf 1$. Hàm: `mlem`. Trong code có một hằng số nhỏ $\varepsilon = 10^{-6}$ để tránh chia cho 0, và ảnh được giữ $\ge \varepsilon$.

## 5. OSEM

OSEM (Hudson & Larkin, 1994) chia tập góc chiếu thành $S$ tập con không chồng lấn $S_1, \dots, S_S$. Repo dùng cách chia xen kẽ: tập con thứ $r$ gồm các góc $\{r, r+S, r+2S, \dots\}$ (`make_subsets`). Ảnh được cập nhật lần lượt theo từng tập con:

$$f^{(k, r)} = \frac{f^{(k, r-1)}}{A_{S_r}^T \mathbf 1}\; A_{S_r}^T\!\left[\frac{g_{S_r}}{A_{S_r} f^{(k, r-1)}}\right],
\qquad r = 1, \dots, S$$

```mermaid
flowchart TD
    G[/"Dữ liệu đo g"/] --> D["Chia các góc chiếu thành S tập con S₁ … S_S<br/>tính s_r = A_Srᵀ1 cho từng tập (một lần)"]
    D --> I["Khởi tạo f = 1, k = 0"]
    I --> J["r = 1"]
    J --> P["Chiếu thuận trên tập con: ḡ = A_Sr f"]
    P --> R["Tỉ số: g_Sr / ḡ"]
    R --> B["Chiếu ngược trên tập con: c = A_Srᵀ[g_Sr / ḡ]"]
    B --> U["Cập nhật ngay: f ← f · c / s_r"]
    U --> QR{"r < S ?"}
    QR -- Có --> NR["r ← r + 1"]
    NR --> P
    QR -- Không --> QK{"k + 1 < NITER ?"}
    QK -- Có --> NK["k ← k + 1"]
    NK --> J
    QK -- Không --> O[/"Kết quả"/]
```

Điểm khác với MLEM: ảnh được cập nhật **ngay sau mỗi tập con**, và tập con tiếp theo dùng ảnh vừa cập nhật đó. Với $S = 1$, lưu đồ này trùng với lưu đồ MLEM.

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

```mermaid
flowchart TD
    G[/"Dữ liệu đo g"/] --> S["Tính độ nhạy s = Aᵀ1 (một lần)"]
    S --> I["Khởi tạo f(0) = 1, k = 0"]
    I --> F["Ảnh hiện tại f(k)"]
    F --> P["Chiếu thuận: ḡ = A f(k)"]
    P --> B["Chiếu ngược: c = Aᵀ[g / ḡ]"]
    B --> U["Bước MLEM: f_MLEM = f(k) · c / s"]
    F --> M["Trung vị cửa sổ w × w của ảnh cũ:<br/>M = median(f(k))"]
    M --> PEN["Hệ số phạt:<br/>P = 1 + β (f(k) − M) / M"]
    U --> D["f(k+1) = f_MLEM / P"]
    PEN --> D
    D --> Q{"k + 1 < NITER ?"}
    Q -- Có --> K["k ← k + 1"]
    K --> F
    Q -- Không --> O[/"Kết quả"/]
```

Nhánh bên trái là một bước MLEM. Nhánh bên phải tính hệ số phạt **từ ảnh cũ f(k)**, đó chính là One-Step-Late. Hai nhánh gặp nhau ở phép chia. Với $\beta = 0$ thì $P = 1$, và lưu đồ trở về MLEM.

Cách hiểu trực quan:
- Pixel cao hơn trung vị lân cận (thường là nhiễu dạng đốm) bị **giảm**. Pixel thấp hơn trung vị thì được **tăng**.
- Biên và các vùng đủ lớn để "sống sót" qua bộ lọc trung vị thì hầu như không bị phạt. Vì vậy MRP phân biệt tín hiệu với nhiễu theo **kích thước không gian**, chứ không theo biên độ.
- Cửa sổ lớn (7 × 7) làm các cấu trúc nhỏ, như quả cầu 13 mm của NEMA, bị coi là nhiễu, nên bị thu nhỏ và giảm cường độ.
- β lớn làm ảnh mịn hơn nhưng dễ mất chi tiết. $\beta = 0$ chính là MLEM.
- Ảnh đơn điệu cục bộ, chẳng hạn một dốc tuyến tính, là **điểm bất động** của tiên nghiệm: $M_j = f_j$ nên hệ số phạt bằng 1.

**Miền hợp lệ của β.** Vì $f_j \ge 0$ nên $(f_j - M_j)/M_j \ge -1$, suy ra hệ số phạt $\ge 1 - \beta$. Với $\beta \le 1$, hệ số phạt **luôn dương** và thuật toán xác định tốt. Với $\beta > 1$, tại các pixel có $f_j < M_j(1 - 1/\beta)$ (thường ở rìa vùng lạnh), hệ số phạt ≤ 0. Code khi đó kẹp nó về $\varepsilon$, nên pixel bị nhân khoảng $1/\varepsilon$ và ảnh phân kỳ. Bạn vẫn có thể thử β > 1 để tìm hiểu. Trường hợp hệ số phạt ≤ 0 xảy ra thì `summary()` sẽ in cảnh báo, và số lượt được ghi trong `n_penalty_clipped`.

Khác với MLEM, RMSE của MAP-MRP **ổn định** sau khi hội tụ. Tuy nhiên MAP-MRP hội tụ chậm hơn: với NEMA ở $5\cdot10^6$ số đếm, cần khoảng 200 vòng. Nếu RMSE nhỏ nhất rơi vào vòng cuối, `summary()` sẽ báo "chưa hội tụ".

## 7. OSEM-MRP

Theo Seret (1998), OSEM-MRP thực hiện một vòng OSEM qua đủ $S$ tập con, sau đó áp dụng hệ số phạt MRP **một lần**. Hệ số phạt được tính theo One-Step-Late, tức là trên ảnh **ở đầu vòng lặp**, giống hệt MAP-MRP:

```
với mỗi vòng lặp k:
    f_cũ ← f
    với mỗi tập con r = 1..S:
        f ← f / (A_Srᵀ 1) · A_Srᵀ [ g_Sr / (A_Sr f) ]
    M ← median_filter(f_cũ, w × w)
    f ← f / (1 + β (f_cũ − M) / M)
```

```mermaid
flowchart TD
    G[/"Dữ liệu đo g"/] --> D["Chia S tập con, tính s_r = A_Srᵀ1 (một lần)"]
    D --> I["Khởi tạo f = 1, k = 0"]
    I --> F["Ảnh đầu vòng f(k)"]
    F --> SUB["Một vòng OSEM qua đủ S tập con<br/>(lưu đồ mục 5) → f(k,S)"]
    F --> M["Trung vị cửa sổ w × w của ảnh đầu vòng:<br/>M = median(f(k))"]
    M --> PEN["Hệ số phạt:<br/>P = 1 + β (f(k) − M) / M"]
    SUB --> D2["f(k+1) = f(k,S) / P"]
    PEN --> D2
    D2 --> Q{"k + 1 < NITER ?"}
    Q -- Có --> K["k ← k + 1"]
    K --> F
    Q -- Không --> O[/"Kết quả"/]
```

Hàm: `osem_mrp`. Có hai trường hợp đặc biệt, được kiểm tra trong `tests/`:
- $S = 1$ thì OSEM-MRP trùng với MAP-MRP.
- $\beta = 0$ thì OSEM-MRP trùng với OSEM.

> Nếu tính hệ số phạt trên chính ảnh vừa cập nhật, tức $f/P(f)$, phép toán trở thành một bộ lọc hậu xử lý chứ không còn là One-Step-Late. Khi đó $S = 1$ sẽ không còn trùng với MAP-MRP.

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
