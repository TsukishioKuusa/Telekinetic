# Benchmark EEGNet trên dữ liệu Muse 2 thật: tóm tắt và kết quả

Cập nhật sau khi benchmark hoàn tất lúc 22:17:46 ngày 24/12/2026 (204/204 phần, không lỗi).

**Kết luận: chưa có bằng chứng EEGNet đọc được tưởng tượng vận động trên bộ dữ liệu này.** EEGNet (0.63) không hơn
đối chứng chỉ dùng mắt, cơ và chuyển động (0.61), p = 0.71.

Bổ sung cho bản "Muse 2 → myCobot 280 Pi — Project Handoff".

## 1. Chạy lại hoặc chạy tiếp benchmark

Chạy lại đúng lệnh này. Các phần đã xong được giữ, chỉ phần đang tính dở phải làm lại.

```powershell
cd "D:\Data\Telekinetic\noise-filtering-and-translation-pipeline"
.\run.cmd benchmark --workers 2
```

Xem tiến độ ở cửa sổ khác:

```powershell
Get-Content "D:\Data\Telekinetic\noise-filtering-and-translation-pipeline\logs\benchmark.log" -Encoding UTF8 -Tail 20 -Wait
```

**Trước khi benchmark xong, không sửa** `telekinetic/decoders.py`, `dsp.py`, `training.py`, và không thêm/bớt/đổi tên
bản ghi. Nếu đổi, lần chạy sau sẽ tính lại từ đầu trong một thư mục mới. Không xóa `results/public_benchmark_parts/`.

## 2. Đã làm

**Tìm nguyên nhân lần chạy trước bị dừng (exit code 4)**
- Code dự án không có chỗ nào trả về 4; `run.cmd` đổi mọi lỗi thành 1. Nguồn gốc số 4 chưa xác định được.
- Windows ghi nhận máy được tắt bình thường lúc 19:55:00 ngày 24/12, không phải crash. Có thể benchmark bị ngắt
  lúc đó, nhưng không có log để khẳng định.
- Lần đó không lưu lại kết quả EEGNet/ShallowConvNet nào, vì bản cũ chỉ ghi file khi xong toàn bộ.

**Sửa `telekinetic/benchmark.py`** (cách tính điểm không đổi)
- Ghi log ra `logs/benchmark.log`, kể cả chi tiết lỗi.
- Lưu ngay từng phần vào `results/public_benchmark_parts/`, chạy lại thì tiếp tục.
- Một phần bị lỗi không làm dừng các phần khác.
- Giảm khoảng 0,7 GB RAM mỗi tiến trình ở bài kiểm tra chéo ngày.

**Kiểm thử:** thêm `tests/test_benchmark.py` (4 test, dữ liệu ngẫu nhiên). Toàn bộ 41 test đều qua.

## 3. Benchmark gồm những gì

204 phần = 180 (6 hệ thống × 30 bản ghi) + 24 (6 hệ thống × 4 fold chéo ngày).

- **Riêng từng bản ghi:** học và kiểm tra trong cùng bản ghi, tách theo khối. 17/30 bản ghi đủ khối.
- **Chéo ngày:** học từ những ngày khác, kiểm tra trên ngày chưa thấy, dùng cả 30 bản ghi. File không ghi tên người,
  nên đây không chắc là kiểm tra trên người hoàn toàn mới.

Bản ghi 17/06 chỉ có 36 cửa sổ vì một điện cực mất tín hiệu gần 40% thời gian (không phải lỗi bộ chuyển đổi).
Nó không đủ khối cho phần thứ nhất, nhưng vẫn nằm trong phần chéo ngày.

## 4. Kết quả

Nguồn: `results/public_benchmark.md`. Đoán mò = 0.33. Ba baseline ra đúng số của lần chạy lúc 19:31.

### 4.1 Riêng từng bản ghi (17 bản ghi)

| Hệ thống | Balanced acc. | Tỉ lệ có đoán | Acc. khi có đoán | Độ lệch giữa bản ghi |
|---|---|---|---|---|
| EEGNet + cổng (pipeline) | 0.63 | 1.00 | 0.63 | 0.16 |
| ShallowConvNet + cổng | 0.67 | 1.00 | 0.68 | 0.17 |
| PSD 8-12 Hz + LDA + cổng | 0.49 | 1.00 | 0.50 | 0.11 |
| EEGNet, không cổng | 0.62 | 1.00 | 0.62 | 0.16 |
| Baseline Muse (5 dải tần thô + LDA) | 0.66 | 1.00 | 0.66 | 0.15 |
| Đối chứng: chỉ mắt, cơ, chuyển động | 0.61 | 1.00 | 0.61 | 0.19 |

### 4.2 So sánh theo cặp (17 bản ghi)

| So sánh | Chênh lệch | Wilcoxon p | Số bản ghi hơn/kém |
|---|---|---|---|
| **EEGNet + cổng trừ đối chứng** | +0.017 | 0.712 | 10/7 |
| EEGNet + cổng trừ ShallowConvNet + cổng | -0.044 | 0.013 | 5/12 |
| EEGNet + cổng trừ PSD + LDA + cổng | +0.135 | 0.003 | 14/3 |
| EEGNet + cổng trừ EEGNet, không cổng | +0.009 | 0.679 | 7/9 |
| EEGNet + cổng trừ Baseline Muse | -0.032 | 0.132 | 5/12 |
| **ShallowConvNet + cổng trừ đối chứng** | +0.061 | 0.174 | 11/6 |
| ShallowConvNet + cổng trừ Baseline Muse | +0.012 | 0.963 | 8/9 |

Các giá trị p chưa hiệu chỉnh cho việc so sánh nhiều lần. Hai dòng cuối và cột hơn/kém
được tính thêm từ `results/public_benchmark.json`.

### 4.3 Chéo ngày, không hiệu chuẩn (30 bản ghi)

| Hệ thống | Balanced acc. | Tỉ lệ có đoán | Acc. khi có đoán |
|---|---|---|---|
| EEGNet + cổng (pipeline) | 0.54 | 1.00 | 0.55 |
| ShallowConvNet + cổng | 0.56 | 1.00 | 0.57 |
| PSD 8-12 Hz + LDA + cổng | 0.42 | 1.00 | 0.42 |
| EEGNet, không cổng | 0.52 | 1.00 | 0.52 |
| Baseline Muse (5 dải tần thô + LDA) | 0.54 | 1.00 | 0.54 |
| Đối chứng: chỉ mắt, cơ, chuyển động | 0.53 | 1.00 | 0.53 |

### 4.4 Nhầm ở đâu (chéo ngày)

Tính thêm từ các phần đã lưu. "Đúng bên" chỉ xét các đoạn trái/phải mà mô hình cũng đoán trái hoặc phải (đoán mò = 0.50).

| Hệ thống | Đang nghỉ mà đoán trái/phải | Đúng bên trái/phải |
|---|---|---|
| EEGNet + cổng (pipeline) | 51% | 0.64 |
| ShallowConvNet + cổng | 41% | 0.72 |
| PSD 8-12 Hz + LDA + cổng | 38% | 0.51 |
| EEGNet, không cổng | 60% | 0.61 |
| Baseline Muse | 41% | 0.69 |
| Đối chứng: chỉ mắt, cơ, chuyển động | 43% | 0.71 |

Đây là từng lượt đoán khoảng 4 giây, chưa qua ngưỡng tin cậy và bước xác nhận của hệ thống trực tiếp, nên không phải
tỉ lệ tay máy chạy sai.

## 5. Nhận xét

- **EEGNet so với đối chứng:** ngang nhau ở cả hai cách đánh giá. Về phân biệt trái/phải chéo ngày, đối chứng còn cao hơn
  (0.71 so với 0.64).
- **EEGNet so với Baseline Muse:** không hơn. Mạng sâu chưa đem lại lợi ích so với 5 dải tần + LDA.
- **ShallowConvNet:** cao nhất, nhưng chưa hơn đối chứng một cách chắc chắn (p = 0.17). Đây là ứng viên để thử tiếp, chưa phải
  lý do để đổi mô hình chính.
- **Có cổng so với không cổng:** không khác rõ. Hầu hết cửa sổ vốn đã qua cổng, và bộ này không có khối cắn hàm hay lắc đầu,
  nên kết quả không nói gì về ích lợi của cổng khi dùng trực tiếp.
- **Chéo ngày:** giảm từ 0.63 xuống 0.54 với EEGNet. Hai con số dùng tập bản ghi khác nhau nên chỉ so sánh gần đúng.

**Điều kết quả này không chứng minh:** nó không chứng minh EEGNet chỉ đọc nhiễu. Đặc trưng 1-4 Hz của đối chứng có thể chứa
cả sóng não. Mỗi trạng thái cũng chỉ có 2-9 khối dài trong một bản ghi, nên tín hiệu trôi theo thời gian có thể bị nhầm thành
khác biệt giữa các trạng thái. Đối chứng dao động từ 0.09 đến 0.94 giữa các bản ghi, phù hợp với khả năng đó.

Bộ dữ liệu không có cắn hàm, nên bước xác nhận chưa được đánh giá trên người thật.

## 6. Việc tiếp theo

- [x] Benchmark xong, không lỗi
- [x] Ba baseline khớp số cũ
- [x] Điền kết quả và nhận xét
- [ ] Đo người thật với Muse 2, theo nhiều khối ngắn, thứ tự trái/phải/nghỉ ngẫu nhiên, lặp lại ở nhiều ngày
- [ ] Chạy `.\run.cmd compare --subject P01`: EEGNet hoặc ShallowConvNet có hơn đối chứng không
- [ ] Chọn mô hình chính dựa trên dữ liệu đó. Hiện tại giữ EEGNet
- [ ] So sánh điều kiện A/B/C, báo cáo số lệnh sai mỗi phút
- [ ] Thử tay máy ở chế độ dry-run. Chưa bật `--enable-motion`
