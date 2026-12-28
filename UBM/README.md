# Từ ý nghĩ tới tay máy: đoán, hỏi, xác nhận

Pipeline đoán hành động từ EEG của Muse 2, hỏi lại người đeo, và chỉ ra lệnh cho myCobot 280 Pi khi người đó cắn hàm đồng ý.

```
EEG 4 kênh ─► lọc 1–40 Hz ─► EEGNet ─► "nghĩ tay trái, 78%" ─► máy hỏi: QUAY TRÁI? ─┐
TP9/TP10 ───► cơ hàm 20–100 Hz ─► cắn hàm trong 4 giây = ĐỒNG Ý ─────────────────────┼─► LỆNH ─► tay máy
ACC + GYRO ─► đầu cử động ─► bỏ đoạn EEG đó và hủy câu hỏi ──────────────────────────┘
```

| Nghĩ | Hành động |
|---|---|
| Tưởng tượng nắm tay trái | Quay trái 10° |
| Tưởng tượng nắm tay phải | Quay phải 10° |
| Không nghĩ gì đặc biệt | Không làm gì, không hỏi |

Đổi cặp ý nghĩ trong `[tasks]` của `config.toml` (`left`, `right`, `math`, `music`, `memory`), rồi hiệu chuẩn lại.

## Chạy

Bật Bluetooth và Muse 2, đóng ứng dụng Muse trên điện thoại và cửa sổ `MuseLSL.cmd`.

1. **`1_Hieu_chuan.cmd`** (khoảng 5,5 phút ghi, rồi 1–2 phút huấn luyện). Luôn mở mắt và làm theo màn hình.
2. **`2_Chay_truc_tiep.cmd`**. Giữ ý nghĩ khoảng 4 giây. Khi máy hỏi đúng thì cắn chặt hàm 1 giây; hỏi sai thì cứ để yên.
3. **`3_So_sanh.cmd`** lưu `models/<mã>/report.md`.

Nhiều người đo: thêm `--subject P01`.

Khi máy hỏi có 1 tiếng bíp cho hành động thứ nhất, 2 tiếng cho hành động thứ hai.

## Nối tay máy

Mặc định **chưa nối**: lệnh chỉ in ra màn hình. Để nối:

1. Chép `pi/arm_server.py` vào Raspberry Pi của myCobot.
2. Trên Pi, chạy thử không chuyển động: `python3 arm_server.py --token MA_BI_MAT`
3. Trên laptop: `.\2_Chay_truc_tiep.cmd --arm IP_CUA_PI --arm-token MA_BI_MAT`
4. Khi log trên Pi đã đúng: cố định đế, dọn trống xung quanh, để tay ở công tắc nguồn, rồi thêm `--enable-motion` trên Pi.

Pi giữ quyền quyết định cuối: chỉ nhận tên hành động có trong danh sách, mỗi lệnh dùng một lần trong 1 giây, mỗi bước tối đa 15°, không quá ±30° so với tư thế lúc khởi động. Mất kết nối 2 giây thì dừng. Góc và tốc độ sửa ở đầu tệp này. Dữ liệu gửi không mã hóa, nên chỉ dùng trong mạng riêng.

## Phiên nghiên cứu

```powershell
.\run.cmd session --subject P01 --condition C   # 6 phút: 12 ra lệnh, 6 nghỉ, 6 lắc đầu
.\run.cmd compare --subject P01
```

| Điều kiện | Xác nhận |
|---|---|
| A | Không hỏi, đoán xong làm luôn |
| B | Nghĩ lại cùng ý nghĩ |
| C | Cắn hàm |

Báo cáo có hai phần:

- **Đoán ý nghĩ:** EEGNet, ShallowConvNet, PSD+LDA, baseline Muse (năm dải tần của EEG thô + LDA), và một **đối chứng** chỉ dùng tín hiệu mắt, cơ và chuyển động.
- **Cả hệ thống:** đúng hành động, lệnh sai mỗi phút, độ trễ, khi có và không có xác nhận, IMU.

Để kết quả đáng tin:

- Dữ liệu được chia theo cả khối. Chia ngẫu nhiên từng cửa sổ sẽ cho độ chính xác ảo rất cao.
- Đoạn bị cổng loại vẫn tính là sai, nên pipeline không được lợi nhờ bỏ dữ liệu khó.
- Nếu đối chứng ngang EEGNet, chưa thể kết luận là đọc được ý nghĩ.
- Hiệu chuẩn trước, ghi phiên sau, không chỉnh ngưỡng theo kết quả phiên.

## Dữ liệu Muse 2 công khai

`.\run.cmd benchmark` tải (178 MB) và chạy trên bộ [Muse 2 motor imagery](https://www.kaggle.com/datasets/muhammadatefelkaffas/eeg-muse2-motor-imagery-brain-electrical-activity) (19 người; nghỉ, trái, phải; giấy phép MIT). Kết quả ở `results/public_benchmark.md`. Bộ này không có cắn hàm theo yêu cầu, nên chỉ đánh giá được phần đoán ý nghĩ.

## So sánh Universal Brain (chỉ ngoại tuyến)

Thư mục này là bản sao của `noise-filtering-and-translation-pipeline`, thêm Universal Brain Model (UBM) của Meta làm một mô hình đoán ý nghĩ nữa. UBM **không** có trong `live`, không nối với cổng cắn hàm, cổng IMU hay tay máy.

```powershell
.\run.cmd ablation --subject P01                  # ghi khoảng 11 phút: nhắm mắt, nghỉ, nói, nhai, ngáp, lắc đầu, cắn hàm
.\run.cmd volunteer --subject P01                 # ghi phiên tình nguyện viên 12 phút (thêm --full: 27 phút, 13 phần)
.\run.cmd fif --subject P01                       # chuyển bản ghi .npz sang .fif (volunteer và ablation tự làm sẵn)
.\run.cmd ubm --subject P01                       # ngữ cảnh lớn dần trong từng lượt (mặc định)
.\run.cmd ubm --subject P01 --context strict      # đúng 8 giây
.\run.cmd ubm --public --workers 3                # 3 bản ghi công khai nhỏ, tải khoảng 15 MB
```

Có hai nhiệm vụ, chọn bằng `[ubm] task` hoặc `--task`; mỗi nhiệm vụ cần bản ghi riêng:

- `alpha` (mặc định, là Key 1 trong bài báo): **nhắm mắt = chọn**, mọi thứ khác = không chọn. Khi nhắm mắt thì chờ tiếng bíp rồi mở mắt đọc hướng dẫn tiếp theo; 3 giây mở mắt đó không được tính. Bật loa.
- `imagery`: tưởng tượng nắm tay trái/phải như phần chạy trực tiếp (ghi khoảng 9 phút). `--public` luôn dùng nhiệm vụ này.

Lưu ý khi ghi và đọc kết quả `alpha`:

- Màn hình ghi vẫn hiện dòng "Luôn mở mắt" (dùng chung với phần chạy trực tiếp). Ở lượt NHẮM MẮT thì cứ nhắm mắt.
- Nhắm mắt cũng làm mất chớp mắt. Nếu dòng **đối chứng** (chỉ mắt, cơ, chuyển động) ngang UBM hay EEGNet thì chưa thể kết luận mô hình đọc sóng alpha.
- Trên bản ghi mô phỏng, câu hỏi đến khoảng 5 giây sau hướng dẫn; với `--context strict` là khoảng 12 giây.
- Lệnh `ubm` chạy khoảng 8 phút cho một bản ghi 11 phút.
- Thử không cần vòng: `.\run.cmd ablation --simulate --subject sim`, rồi `.\run.cmd ubm --subject sim`. Số liệu mô phỏng không phải kết quả nghiên cứu.

Kết quả ở `results/ubm_*.md`: balanced accuracy, số lần hỏi sai mỗi phút nghỉ (tách theo hoạt động), độ trễ từ lúc có hướng dẫn. Embedding lưu ở `embeddings/`, xóa được để lấy lại dung lượng. Chỉnh trong `[ubm]` của `config.toml`. Cần Python 3.12 trở lên; trọng số (200 MB) tải ở lần chạy đầu và có giấy phép CC BY-NC 4.0 (phi thương mại).

## Kết quả đầu ra

| Nơi | Nội dung |
|---|---|
| LSL `Telekinetic-Command` | JSON có `label` (ý nghĩ), `command` (hành động), `confidence`, `t` |
| LSL `Telekinetic-Clean`, `logs/live_*_clean.csv` | EEG đã lọc, µV, 256 Hz |
| `logs/live_*_events.jsonl` | Xác suất mỗi 0,25 giây, câu hỏi, cắn hàm, lệnh, lần hủy |

## Thử không cần vòng

```powershell
.\run.cmd calibrate --simulate --subject sim
.\run.cmd session --simulate --subject sim --condition C --speed 5
.\.venv\Scripts\python.exe -m pytest -q
```

Người mô phỏng tự cắn hàm khi máy hỏi đúng. Kết quả chỉ cho biết phần mềm chạy đúng.

## Chỉnh khi cần (`config.toml`)

- Máy hỏi quá ít: giảm `ask_threshold`. Hỏi bừa: tăng `ask_threshold` hoặc `average_windows`.
- Không nhận cắn hàm: hiệu chuẩn lại, rồi mới giảm `jaw.z_threshold`.
- Luôn báo "cử động đầu": ngồi yên và hiệu chuẩn lại.

| Tệp trong `telekinetic/` | Việc |
|---|---|
| `muse_stream.py`, `sources.py` | Bluetooth → LSL, đọc luồng |
| `dsp.py`, `gates.py` | Bộ lọc, cổng cắn hàm, cổng IMU |
| `decoders.py`, `fusion.py`, `pipeline.py` | Mô hình, đối thoại hỏi và xác nhận, ghép tất cả |
| `arm.py` (và `pi/arm_server.py`) | Tay máy |
| `protocol.py`, `live.py`, `training.py` | Kịch bản đo, vòng chạy trực tiếp, huấn luyện và so sánh |
| `universal_brain.py`, `ablation.py` | UBM và so sánh ngoại tuyến |
| `public_data.py`, `benchmark.py`, `simulate.py` | Dữ liệu công khai, mô phỏng |
