# matmoc

Dự án Python nhận ảnh chân dung đã cắt sát một khuôn mặt và trả về mã người có ảnh mẫu gần nhất trong 40 người đã đăng ký (s1 đến s40). Ảnh đầu vào nên chụp chính diện, nền đơn giản, bố cục giống ảnh mẫu. Với người ngoài tập dữ liệu, chương trình vẫn trả về một mã trong tập.

## Chạy thử trên Windows

Mở PowerShell tại thư mục dự án. Các lệnh dưới đây dùng Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py predict examples/s1-9.png
.\.venv\Scripts\python app.py test
```

Ảnh ví dụ có nhãn thật là s1. Thay đường dẫn bằng ảnh PNG hoặc JPEG của bạn để đối chiếu. Cơ sở dữ liệu đi kèm đã có đủ ảnh, nên hai lệnh cuối chạy được ngoại tuyến.

## Xem lưới điểm khuôn mặt

[MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) ước lượng 478 điểm mốc trên khuôn mặt. Lệnh sau tạo ảnh PNG đặt ảnh gốc cạnh ảnh có lưới và xuất tọa độ cùng danh sách cạnh ra JSON.

```powershell
.\.venv\Scripts\python -m pip install mediapipe==0.10.32
.\.venv\Scripts\python face_mesh.py examples/s1-9.png examples/s1-9-mesh.png --graph examples/s1-9-mesh.json
```

Script dùng `face_landmarker.task` cạnh `face_mesh.py`. Có thể chỉ định đường dẫn khác bằng `--model`. Trong JSON, chỉ số của điểm trong `nodes` là ID dùng trong `edges`. Tọa độ `x` và `y` được chuẩn hóa theo kích thước ảnh, còn `z` là độ sâu tương đối do model ước lượng.

## Dữ liệu và phương pháp

Bộ ORL do Olivetti Research Laboratory (AT&T Laboratories Cambridge) cung cấp. Có 40 người, mỗi người 10 ảnh xám kích thước 92 × 112 pixel. [Kho ảnh gốc của Cambridge](https://www.cl.cam.ac.uk/Research/DTG/attarchive/pub/data/att_faces.zip)

Tệp `faces.sqlite3` có bảng `samples`. Mỗi bản ghi chứa mã người (`person`), số thứ tự ảnh (`shot`), nhóm sử dụng (`split`) và dữ liệu ảnh gốc (`pgm`). Khóa chính là cặp mã người và số thứ tự ảnh. Ảnh số 1–8 thuộc nhóm đối chiếu, ảnh số 9–10 thuộc nhóm kiểm thử. Ảnh ví dụ là bản PNG của ảnh kiểm thử số 9 người s1.

Chương trình thu nhỏ ảnh xám còn 32 × 40 pixel, trừ độ sáng trung bình và chuẩn hóa vector về độ dài 1. Kết quả là nhãn của ảnh đối chiếu có độ tương đồng cosine cao nhất. Lệnh `test` đếm số lần dự đoán đúng trên 80 ảnh giữ riêng.

Để tạo lại dữ liệu, chạy `python app.py prepare` trong môi trường đã cài các thư viện. Lệnh tải tệp ZIP từ Cambridge, xác minh SHA-256 rồi nhập ảnh vào SQLite trong một giao dịch. Nếu đã có ZIP, dùng `python app.py prepare --archive duong-dan/att_faces.zip`.
