# Tái tạo ảnh SPECT bằng thuật toán lặp

🌐 [English](README.md) | **Tiếng Việt**

Repo này mô phỏng và đánh giá các phương pháp tái tạo ảnh lặp cho SPECT 2D: **MLEM**, **MAP-MRP** (MAP-EM với tiên nghiệm gốc trung vị) và **OSEM-MRP**. Phương pháp giải tích **FBP** được dùng làm mốc so sánh. Các phương pháp được thử trên ba phantom số (NEMA NU 1-2018, mức xám, Shepp–Logan) với nhiều mức số đếm.

Repo đi kèm đồ án tốt nghiệp *"Đánh giá phương pháp tái tạo hình ảnh SPECT sử dụng thuật toán lặp trên một số phantom điển hình"* (Đại học Bách khoa Hà Nội, 2026).

## Điểm chính
- Toàn bộ thuật toán nằm trong một gói Python nhỏ, [`spect_recon`](spect_recon/). Mỗi notebook là một thí nghiệm ngắn và độc lập.
- Notebook được đánh số theo thứ tự các kết quả ở chương III của đồ án.
- Mỗi notebook có một ô **thông số** riêng: phantom, số đếm, số vòng lặp, β, cửa sổ trung vị, số tập con.
- Các phương pháp trong cùng một thí nghiệm dùng **chung một realization nhiễu Poisson**. Hạt giống (seed) được cố định nên kết quả tái lập được.

## Quy trình

```mermaid
flowchart LR
    P["Phantom<br/>(data/*.png)"] --> R["Biến đổi Radon<br/>sinogram"]
    R --> N["Nhiễu Poisson<br/>(số đếm)"]
    N --> FBP & MLEM & MAP["MAP-MRP"] & OS["OSEM-MRP"]
    FBP & MLEM & MAP & OS --> E["RMSE · SSIM ·<br/>log-likelihood · profile"]
```

## Cấu trúc repo
```
spect-iterative-reconstruction/
├── README.md / README.vi.md
├── requirements.txt
├── data/                          # phantom đầu vào, PNG 8-bit, 300 × 300
│   ├── phantom_nema300.png
│   ├── phantom_grayscale300.png
│   └── phantom_shepplogan300.png
├── docs/
│   ├── algorithms.vi.md / .md     # nguyên lý: mô hình, MLEM, OSEM, MAP-EM, MRP, chỉ số đánh giá
│   └── usage.vi.md / .md          # cài đặt, chạy, chỉnh sửa và mở rộng
├── spect_recon/                   # code dùng chung
│   ├── paths.py                   # đường dẫn repo và data/
│   ├── phantoms.py                # tạo / lưu / đọc phantom
│   ├── projection.py              # phép chiếu Radon, bản đồ độ nhạy, nhiễu Poisson
│   ├── reconstruction.py          # fbp, mlem, map_mrp, osem_mrp
│   ├── metrics.py                 # rmse, ssim, log-likelihood, profile
│   └── plotting.py                # hàm vẽ đồ thị
├── tests/
│   └── test_principles.py     # kiểm tra theo lý thuyết
└── notebooks/
    ├── 01_phantoms.ipynb
    ├── 02_FBP_vs_MLEM.ipynb
    ├── 03_MLEM_vs_MAP-MRP.ipynb
    ├── 04_MRP_parameter_survey.ipynb
    └── 05_MAP-MRP_vs_OSEM-MRP.ipynb
```

| Notebook | Thí nghiệm | Mục trong đồ án |
|---|---|---|
| `01_phantoms` | Tạo phantom NEMA, mức xám, Shepp–Logan; xem sinogram | 2.4.1–2.4.2 |
| `02_FBP_vs_MLEM` | FBP và MLEM: ảnh, profile, sự hội tụ (RMSE, SSIM, log-likelihood), khảo sát số đếm | 3.1, 3.2.1–3.2.3 |
| `03_MLEM_vs_MAP-MRP` | MLEM và MAP-MRP: ảnh, profile, sự hội tụ, khảo sát số đếm | 3.1, 3.2.1–3.2.4 |
| `04_MRP_parameter_survey` | Ảnh hưởng của cửa sổ trung vị (3, 5, 7) và β (0–2) | 2.4.5, 3.2.5 |
| `05_MAP-MRP_vs_OSEM-MRP` | Tốc độ và chất lượng của OSEM-MRP; khảo sát số tập con | 3.2.6 |

## Bắt đầu nhanh
```bash
git clone https://github.com/pvd2201/spect-iterative-reconstruction.git
cd spect-iterative-reconstruction
pip install -r requirements.txt
```
Mở thư mục repo bằng VS Code (hoặc chạy `jupyter lab`), rồi chạy lần lượt các notebook trong `notebooks/`. Ảnh phantom đã có sẵn trong `data/`.

Dùng trực tiếp gói `spect_recon`:
```python
import spect_recon as sr

image = sr.load_phantom("nema")
measured, _ = sr.simulate_measurement(image, counts=int(5e6), seed=0)
res = sr.map_mrp(measured, niter=200, beta=0.8, window=5, reference=image)
print(res.summary())
```

Xem chi tiết trong **[hướng dẫn sử dụng](docs/usage.vi.md)** và phần lý thuyết trong **[nguyên lý thuật toán](docs/algorithms.vi.md)**.

## Thông số mặc định
Mọi thông số đều thay đổi được trong ô **Thông số** của từng notebook. Giá trị mặc định chỉ là điểm khởi đầu để tìm hiểu thuật toán.

| Thông số | Mặc định |
| --- | --- |
| Kích thước ảnh | 300 × 300 pixel (1 mm/pixel) |
| Góc chiếu | 0°–179°, bước 1° (180 góc) |
| Mức số đếm | 5·10⁵, 1·10⁶, 5·10⁶, 1·10⁷ |
| Cửa sổ trung vị / β của MRP | 5 × 5 / 0,8 (với β ≤ 1, hệ số phạt chắc chắn dương) |
| Số tập con OSEM | 6 (khảo sát: 3–30) |

## Kiểm tra tính đúng của code
Mỗi công thức được đánh dấu trong code bằng nhãn `[Eq. ...]`. **[Bảng tra cứu công thức → code](docs/algorithms.vi.md#bảng-tra-cứu-công-thức--code)** cho biết, với từng công thức, file và vùng dòng cài đặt nó, cùng với test kiểm chứng tương ứng.

`tests/test_principles.py` kiểm tra rằng code tuân theo lý thuyết:
- phép chiếu ngược là chuyển vị của phép chiếu thuận, sai khác một hằng số;
- nhiễu Poisson không chệch;
- log-likelihood của MLEM tăng đơn điệu, MLEM bảo toàn số đếm và giữ ảnh dương;
- MAP-MRP với β = 0 trùng MLEM, và OSEM-MRP với 1 tập con trùng MAP-MRP;
- hệ số phạt MRP dương khi β ≤ 1, và ảnh đơn điệu cục bộ là điểm bất động của tiên nghiệm.

```bash
python -m pytest -q
```

## Kết quả của đồ án
- **FBP** bị ảnh hưởng bởi nhiễu rõ nhất, đặc biệt khi số đếm thấp.
- **MLEM** đạt RMSE nhỏ nhất sau một số vòng lặp, rồi chất lượng giảm dần vì nhiễu bị khuếch đại, dù log-likelihood vẫn tiếp tục tăng.
- **MAP-MRP** giảm nhiễu nhưng vẫn giữ được biên, và RMSE/SSIM ổn định sau khi hội tụ. Cửa sổ trung vị quá lớn (7 × 7) làm các cấu trúc nhỏ như quả cầu 13 mm bị thu hẹp.
- **OSEM-MRP** giảm thời gian tính toán từ 68,5 % (3 tập con) đến 95,1 % (30 tập con) so với MAP-MRP. Tuy nhiên chất lượng ảnh giảm khi số tập con tăng, nên cần cân bằng giữa tốc độ và chất lượng.

## Giới hạn
Phép chiếu là biến đổi Radon lý tưởng, 2D, chùm song song. Mô hình chưa có suy giảm, tán xạ và đáp ứng collimator. RMSE và SSIM cần ảnh gốc, nên chỉ áp dụng được trong mô phỏng.

## Yêu cầu
Python ≥ 3.10, NumPy, SciPy, scikit-image, Matplotlib, Pillow, Jupyter (`requirements.txt`).

## Tác giả
Phạm Văn Dương, ngành Vật lý Y khoa, Khoa Vật lý Kỹ thuật, Đại học Bách khoa Hà Nội.
Giảng viên hướng dẫn: PGS. TS. Nguyễn Văn Thái.
