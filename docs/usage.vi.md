# Hướng dẫn sử dụng repo

🌐 **Tiếng Việt** | [English](usage.md)

1. [Cài đặt](#1-cài-đặt)
2. [Mở repo bằng VS Code](#2-mở-repo-bằng-vs-code)
3. [Chạy các notebook](#3-chạy-các-notebook)
4. [Thay đổi thông số](#4-thay-đổi-thông-số)
5. [Dùng gói `spect_recon` trong code riêng](#5-dùng-gói-spect_recon-trong-code-riêng)
6. [Thêm phantom hoặc thuật toán mới](#6-thêm-phantom-hoặc-thuật-toán-mới)
7. [Lưu thay đổi lên GitHub](#7-lưu-thay-đổi-lên-github)
8. [Kiểm tra tính đúng của code](#8-kiểm-tra-tính-đúng-của-code)
9. [Lỗi thường gặp](#9-lỗi-thường-gặp)

---

## 1. Cài đặt

Cần có **Python 3.10 trở lên**, ví dụ qua [Anaconda](https://www.anaconda.com/download) hoặc python.org, và **Git**.

```bash
git clone https://github.com/pvd2201/spect-iterative-reconstruction.git
cd spect-iterative-reconstruction
pip install -r requirements.txt
```

Nếu dùng Anaconda, mở **Anaconda Prompt** để chạy các lệnh trên. Anaconda đã có sẵn hầu hết các thư viện cần thiết.

## 2. Mở repo bằng VS Code

1. Cài [VS Code](https://code.visualstudio.com/), rồi cài hai extension **Python** và **Jupyter** của Microsoft.
2. Chọn **File → Open Folder…** và mở thư mục `spect-iterative-reconstruction`.
   Hãy mở **cả thư mục repo**, không chỉ một file `.ipynb`.
3. Mở một notebook trong `notebooks/`, bấm **Select Kernel** ở góc trên bên phải, rồi chọn môi trường Python đã cài thư viện (ví dụ `anaconda3`).

## 3. Chạy các notebook

Nên chạy các notebook theo thứ tự đánh số. Thứ tự này đi theo chương III của đồ án:

| Notebook | Nội dung | Thời gian (ước tính) |
|---|---|---|
| `01_phantoms` | Tạo 3 phantom, xem sinogram | < 1 phút |
| `02_FBP_vs_MLEM` | FBP và MLEM, sự hội tụ, khảo sát số đếm | ~10 phút |
| `03_MLEM_vs_MAP-MRP` | MLEM và MAP-MRP, profile, khảo sát số đếm | ~25 phút |
| `04_MRP_parameter_survey` | Ảnh hưởng của cửa sổ trung vị và β | ~25 phút |
| `05_MAP-MRP_vs_OSEM-MRP` | Tốc độ và chất lượng của OSEM-MRP | ~10 phút (+ Bảng 3 nếu bật) |

- Bấm **Run All** để chạy cả notebook, hoặc nhấn `Shift + Enter` để chạy từng ô.
- Ảnh phantom đã có sẵn trong `data/`, nên **có thể bỏ qua notebook 01**.
- Ô đầu tiên của mỗi notebook tự tìm thư mục gốc của repo, nên không cần sửa đường dẫn.

## 4. Thay đổi thông số

Mỗi notebook có một ô **Thông số** ở đầu. Chỉ cần sửa ô này rồi chạy lại:

```python
PHANTOM = "nema"          # "nema" | "grayscale" | "shepplogan"
COUNTS = int(5e6)         # tổng số đếm
NITER = 30                # số vòng lặp
BETA = 0.8                # hệ số điều hòa MRP (β ≤ 1: hệ số phạt luôn dương)
WINDOW = 5                # cửa sổ trung vị
SEED = 0                  # cố định nhiễu; None = mỗi lần chạy một nhiễu khác
```

- Muốn tái tạo trên phantom khác, đổi `PHANTOM`. Profile tròn chỉ được vẽ với phantom NEMA.
- Hai phương pháp trong cùng một notebook luôn dùng **chung một sinogram nhiễu**.
- Notebook 05: tăng `NITER` nếu thấy cảnh báo "MAP-MRP đạt RMSE nhỏ nhất ở vòng cuối". Muốn tái lập Bảng 3 thì đặt `RUN_SUBSET_SWEEP = True`.

## 5. Dùng gói `spect_recon` trong code riêng

Mọi thuật toán nằm trong gói [`spect_recon`](../spect_recon/), nên các notebook rất ngắn. Ví dụ tối thiểu, chạy từ thư mục gốc của repo:

```python
import spect_recon as sr

image = sr.load_phantom("nema")                                  # ảnh [0, 1], 300 × 300
measured, _ = sr.simulate_measurement(image, counts=int(1e6), seed=0)

res = sr.map_mrp(measured, niter=200, beta=0.8, window=5, reference=image)
print(res.summary())          # vòng lặp tốt nhất, RMSE, SSIM, thời gian
best = res.best_image         # ảnh tại vòng có RMSE nhỏ nhất
res.rmse, res.ssim            # giá trị theo từng vòng lặp
```

| Module | Nội dung |
|---|---|
| `phantoms.py` | `make_nema`, `make_grayscale`, `make_shepplogan`, `load_phantom`, `save_png` |
| `projection.py` | `forward_project`, `back_project`, `sensitivity_map`, `simulate_measurement` |
| `reconstruction.py` | `fbp`, `mlem`, `map_mrp`, `osem_mrp`, `mrp_penalty`, `ReconResult` |
| `metrics.py` | `rmse`, `ssim`, `poisson_loglike`, `line_profile`, `circular_profile` |
| `plotting.py` | Các hàm vẽ đồ thị dùng chung cho notebook |

Không truyền `reference` (khi không có ảnh gốc) thì thuật toán chỉ trả về ảnh cuối `res.image`.

## 6. Thêm phantom hoặc thuật toán mới

**Phantom mới**
1. Viết hàm `make_<ten>()` trả về mảng 300 × 300, giá trị trong [0, 1], trong `spect_recon/phantoms.py`.
2. Thêm tên file vào `PHANTOM_FILES` trong `spect_recon/paths.py`.
3. Gọi hàm đó trong `01_phantoms.ipynb` để lưu ảnh vào `data/`. Sau đó đặt `PHANTOM = "<ten>"` trong các notebook khác.

Bạn cũng có thể truyền thẳng đường dẫn ảnh: `sr.load_phantom("duong/dan/anh.png")`.

**Thuật toán mới.** Thêm hàm vào `spect_recon/reconstruction.py`, trả về `ReconResult`, và dùng `_Tracker` để ghi RMSE/SSIM/thời gian theo từng vòng. Tạo notebook mới `06_...ipynb` với cùng cấu trúc: ô thiết lập, ô thông số, ô tái tạo, ô đồ thị.

## 7. Lưu thay đổi lên GitHub

Các lệnh cơ bản, chạy trong Terminal của VS Code (**Terminal → New Terminal**):

```bash
git pull                          # 1. lấy bản mới nhất trước khi sửa
# ... sửa code / chạy notebook ...
git status                        # 2. xem file nào đã thay đổi
git add .                         # 3. đánh dấu tất cả thay đổi
git commit -m "Mô tả ngắn thay đổi"   # 4. lưu một phiên bản
git push                          # 5. đẩy lên GitHub
```

Cũng có thể làm bằng giao diện: mở tab **Source Control** (biểu tượng nhánh ở thanh bên trái), nhập mô tả, bấm **Commit**, rồi **Sync Changes**.

Với thay đổi lớn, nên làm trên một nhánh riêng:

```bash
git checkout -b ten-nhanh-moi     # tạo nhánh
git push -u origin ten-nhanh-moi  # đẩy nhánh lên GitHub
```

Sau đó vào trang repo trên GitHub, bấm **Compare & pull request**, rồi **Merge** để gộp vào `main`.

> **Mẹo:** notebook lưu cả ảnh đầu ra nên file khá lớn. Nếu chỉ sửa code, có thể chọn **Clear All Outputs** trước khi commit để diff gọn hơn.
> Không đưa lên GitHub các file cá nhân như bản PDF đồ án, dữ liệu bệnh nhân hay mật khẩu.

## 8. Kiểm tra tính đúng của code

```bash
python -m pytest -q
```

`tests/test_principles.py` kiểm tra thuật toán theo lý thuyết: phép chiếu ngược là chuyển vị, log-likelihood tăng đơn điệu, MAP-MRP với β = 0 trùng MLEM, OSEM-MRP với 1 tập con trùng MAP-MRP, hệ số phạt MRP dương. Nên chạy lại sau mỗi lần sửa `spect_recon/`. Cần cài trước: `pip install pytest`.

## 9. Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `ModuleNotFoundError: No module named 'skimage'` | Kernel đang chọn chưa cài thư viện. Chạy `pip install -r requirements.txt` trong đúng môi trường đó, hoặc chọn kernel Anaconda |
| `StopIteration` ở ô thiết lập | Notebook không nằm trong repo. Hãy mở cả thư mục repo trong VS Code |
| `FileNotFoundError: ... data/phantom_...png` | Chạy `01_phantoms.ipynb` để tạo lại ảnh |
| Chạy rất lâu | Giảm `NITER`, số mức `COUNT_LEVELS` hoặc số giá trị `BETAS` |
| Kết quả mỗi lần chạy khác nhau | Đặt `SEED` là một số nguyên thay vì `None` |
