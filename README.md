# SAPT — Stability-Aware Per-Class Thresholding for ScannerGrouper

Cải tiến cơ chế ngưỡng (thresholding) của module Tổng hợp kết quả trong
[ScannerGrouper](https://...link-paper-goc) (CCS '25), nhằm cải thiện hiệu suất
trên các lớp tổ chức scanner thiểu số mà vẫn ổn định trước sự dịch chuyển phân
phối (distribution shift) giữa tập huấn luyện và tập kiểm thử.

## Tóm tắt vấn đề

Script ngưỡng toàn cục cũ chọn `θ = 0.37` cho lớp `shadowserver`, khiến precision
trên test sụp từ 0.716 (train) xuống 0.288, F1 giảm từ 0.715 → 0.448. Nguyên nhân
là `θ = 0.37` nằm ngay tại điểm "nhảy" của một phân phối lưỡng phương (bimodal) —
rất nhạy với sự thay đổi tỷ lệ unknown giữa train (70.9%) và test (79.5%).

`per_class_threshold_real.py` thêm một **stability check**: chỉ chấp nhận một
ngưỡng `θ` nếu precision tại `θ − LOOKBACK` cũng đạt `≥ PRECISION_MIN`. Điều này
loại các ngưỡng "vừa mới ổn định" (boundary-hopping) và chỉ giữ lại các ngưỡng
đã ổn định trong cả một vùng lân cận.

## Yêu cầu môi trường

- Python 3.8+
- Các package: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib seaborn
```

## Cấu trúc dữ liệu cần có

Script đọc kết quả phân loại cấp-probe (sau voting) từ repository gốc của
ScannerGrouper. Bạn cần đặt project theo cấu trúc sau (đường dẫn được suy ra
tự động từ vị trí file script — không cần sửa code nếu giữ đúng cấu trúc này):

```
scannergrouper/                                  # repo này
├── per_class_threshold_real.py
├── outputs/                                      # tự tạo khi chạy, chứa .png
└── scannergrouper/
    └── scannergrouper-f/
        └── IOMatch-main_per_service_total_sample/
            ├── result_http_merge_month_2_4_2week_train.csv
            ├── result_tls_merge_month_2_4_2week_train.csv
            ├── result_dns_merge_month_2_4_2week_train.csv
            ├── result_http_merge_month_2_4_2week_test.csv
            ├── result_tls_merge_month_2_4_2week_test.csv
            └── result_dns_merge_month_2_4_2week_test.csv
```

Mỗi file CSV cần có ít nhất 3 cột: `ip`, `prediction`, `groundtruth`.

> Dataset `merge_month_2_4_2week` (SelfDeploy-24) lấy từ repository chính thức
> của ScannerGrouper — xem hướng dẫn tải dữ liệu tại `<link repo gốc>`. Nếu bạn
> dùng tên dataset khác, sửa biến `NAME` ở đầu file `per_class_threshold_real.py`.

## Chạy thử nghiệm

```bash
cd scannergrouper
python3 per_class_threshold_real.py
```

Script in ra console theo 5 bước:

1. **Loading data** — đọc và voting kết quả cấp-probe theo từng dịch vụ (HTTP/TLS/DNS)
2. **Preprocessing** — tách tập train cho LogisticRegression (chỉ lớp known) và tập dùng để dò ngưỡng (`train_cp`, bao gồm cả unknown)
3. **Training** — huấn luyện `LogisticRegression` OVR (`class_weight='balanced'`)
4. **Finding thresholds** — dò ngưỡng toàn cục (baseline) và ngưỡng per-class với stability check (fixed)
5. **Evaluating** — so sánh Weighted F1 / Macro F1 giữa baseline và fixed trên tập test, in classification report và per-class detail

Kết quả ghi vào thư mục `outputs/`:

```
outputs/
├── per_class_threshold_results.png
└── threshold_sensitivity.png
```

## Tham số có thể chỉnh

Khai báo ở đầu file `per_class_threshold_real.py`:

| Tham số | Giá trị mặc định | Ý nghĩa |
|---|---|---|
| `PRECISION_MIN` | `0.70` | Precision tối thiểu mà một ngưỡng per-class phải đạt trên `train_cp` |
| `STABILITY_LOOKBACK` | `0.03` | Khoảng lùi để kiểm tra ổn định: `precision(θ − LOOKBACK) ≥ PRECISION_MIN` |
| `DEBUG_CLASSES` | `[18, 19, 20]` (shadowserver, shodan, stretchoid) | Các lớp được in chi tiết từng bước scan ngưỡng để minh họa |
| `NAME` | `'merge_month_2_4_2week'` | Tên dataset, dùng để build đường dẫn tới file CSV |

## Kết quả tham khảo (trên SelfDeploy-24)

| Metric | Baseline (global θ) | Fixed (SAPT) | Δ |
|---|---|---|---|
| Weighted F1 | 0.8650 | 0.8642 | −0.1% |
| Macro F1 (known classes) | 0.6405 | 0.7018 | +9.6% |

Chi tiết từng lớp (threshold, precision/recall/F1 trước–sau) xem trong log console
hoặc bảng tương ứng trong bài báo (`Bảng 7`).

## Giới hạn đã biết

- Lớp `shadowserver` vẫn có F1 thấp (0.448) sau khi fix, do đặc trưng của lớp này
  chồng lấn mạnh với lớp unknown — đây là giới hạn của mô hình phân loại phía
  trước, không phải của cơ chế ngưỡng (xem Mục 6, Hạn chế 1 trong bài báo).
- `STABILITY_LOOKBACK = 0.03` được chọn dựa trên quan sát trực tiếp trên
  SelfDeploy-24 với bước tìm kiếm `0.01`; áp dụng cho dataset khác có thể cần
  điều chỉnh lại.
