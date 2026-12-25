# Muse 2 EEG monitor

Ứng dụng đo EEG 4 kênh TP9, AF7, AF8 và TP10 qua Bluetooth, MuseLSL và PyQtGraph. Cửa sổ 5 giây, tần số danh định 256 Hz. Chạy độc lập với phần điều khiển robot.

## Chạy trên Windows

Cài Python 3.12 có trong PATH và bật Bluetooth. Bật Muse 2, ngắt kết nối trên điện thoại và đóng ứng dụng khác đang dùng vòng. Chạy một trong hai tệp sau trong thư mục này.

- **MuseLSL.cmd** mở biểu đồ và phổ tín hiệu trực tiếp.
- **Do_4_kenh.cmd** mở biểu đồ và lưu thống kê 30 giây sau khoảng 2 giây khởi động. Giữ cửa sổ mở ít nhất 35 giây kể từ lúc sóng xuất hiện. Xem báo cáo Muse_QC_*.json trong thư mục này.

Lần đầu cần Internet để tạo .venv và cài thư viện. Nếu có nhiều thiết bị Muse, chạy từ PowerShell với tên chính xác, ví dụ `.\MuseLSL.cmd --name Muse-XXXX`. Chỉ dùng với Muse 2. Đóng biểu đồ để ngắt kết nối. Nếu Bluetooth bị ngắt, chương trình tự kết nối lại sau vài giây và tiếp tục phát; đoạn gián đoạn hiện thành khoảng trống trong dữ liệu.

## Cài thủ công và kiểm thử

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke_test.py
.\.venv\Scripts\python.exe start_lsl.py --measure
```

Bài kiểm thử mô phỏng kiểm tra lọc, mất gói, bộ đếm quay vòng, tín hiệu phẳng, clipping và giao diện. Không cần đeo vòng cho bước này.

## Đọc biểu đồ

F đổi giữa tín hiệu thô và đã lọc. Space dừng hình trong khi luồng vẫn chạy. R đặt lại cửa sổ 5 giây. Màn hình hiển thị FPS, độ trễ nhận LSL đến vẽ, mẫu bị thiếu và các cảnh báo theo từng kênh.

Bộ lọc nhân quả gồm notch 50 Hz (Q=30) và Butterworth 1–40 Hz (bậc thiết kế 4). Phổ Welch dùng cửa sổ Hann 1 giây, chồng lấn 50%. Các chỉ báo dựa trên dữ liệu thô. Giá trị tuyệt đối từ 990 µV trở lên là sát biên. Độ lệch chuẩn dưới 1 µV trong 1 giây là tín hiệu phẳng. Đây là ngưỡng kiểm tra kỹ thuật. Bộ lọc không khôi phục dữ liệu bị cắt đỉnh.

Gói 12 mẫu ghép theo số thứ tự 16 bit. Sau hai số thứ tự mới, các kênh thiếu được đánh dấu NaN. Báo cáo so sánh RMS 49–51 Hz trên cùng các đoạn hợp lệ trước và sau lọc. Tệp JSON chỉ lưu thống kê. LSL phát EEG thô và có thể được phát hiện trong mạng cục bộ, hãy dùng mạng tin cậy.

Dùng [MuseLSL](https://github.com/alexandrebarachant/muse-lsl/tree/e8e0e9662165b06f5fa1de3380bde7ce8c8feee2) phiên bản 2.5.3 cùng bitstring 4.3.1 để tương thích với bộ giải mã.
