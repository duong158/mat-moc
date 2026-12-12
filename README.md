# matmoc

Matmoc là ứng dụng desktop native (PySide6) nhận diện và tra cứu nhiều khuôn mặt theo thời gian thực trên video, camera và ảnh tĩnh. Hệ thống dùng SCRFD-10G (`det_10g.onnx`) để phát hiện khuôn mặt & 5 điểm mốc, căn chỉnh tương đồng Umeyama và trích vector đặc trưng 512 chiều bằng ArcFace ResNet50 (`w600k_r50.onnx`) qua ONNX Runtime. Hồ sơ người dùng và xác thực quản trị được lưu trong SQLite. FastAPI cung cấp giao diện HTTP cục bộ dùng chung cơ sở dữ liệu.

## Chạy thử trên Windows

Mở PowerShell tại thư mục dự án (khuyến nghị Python 3.13):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python desktop.py
```

Hoặc đóng gói thành tệp thực thi độc lập `dist\Matmoc.exe`:

```powershell
.\build_exe.ps1
```

## Giao diện Desktop (`desktop.py`)

Ứng dụng gồm 2 tab chính:

1. **Nhận diện**:
   - Bấm **Mở video**, **Camera**, **Tra cứu ảnh**, hoặc kéo thả tệp ảnh/video trực tiếp vào cửa sổ.
   - Điều chỉnh **Ngưỡng** cosine (`0,20–0,80`, mặc định `0,35`) và bật **Tiling (mặt xa)** (chia lưới 2×2 có chồng lấn) khi cần phát hiện khuôn mặt nhỏ trên khung hình HD.
   - Khung bên trái hiển thị video/camera/ảnh kèm khung nhận diện và độ tương đồng; khung bên phải liệt kê các hồ sơ đang khớp.
2. **🔒 Quản trị** (bảo vệ bằng tài khoản & mật khẩu mã hóa `scrypt` + muối ngẫu nhiên):
   - Lần đầu mở tab sẽ tạo tài khoản quản trị; khóa tạm thời 30 giây nếu nhập sai 5 lần liên tiếp.
   - Xem thống kê SQLite, tìm kiếm theo tên hoặc `#ID`, thêm người dùng / bổ sung ảnh mẫu (1–8 ảnh/lượt, tối đa 10 MB và 25 megapixel/ảnh), đổi tên, xóa hồ sơ hoặc xóa từng ảnh mẫu, và đổi mật khẩu quản trị.

Hồ sơ được lưu trong `face_profiles.sqlite3` (hoặc theo biến môi trường `MATMOC_DB`, hoặc `%LOCALAPPDATA%\Matmoc\face_profiles.sqlite3` nếu chạy bản `.exe` trong thư mục chỉ đọc). Tệp này lưu tên, vector 512 chiều `float32`, thumbnail JPEG và dấu vân tay SHA-256 để chống trùng lặp tệp ảnh; ảnh gốc không được lưu.

## API cục bộ (`api.py`)

```powershell
.\.venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Mở [Swagger UI](http://127.0.0.1:8000/docs) để gọi API (chỉ phục vụ kết nối cục bộ).

| Phương thức | Đường dẫn | Dữ liệu |
| --- | --- | --- |
| GET | `/profiles` | Liệt kê hồ sơ và số mẫu |
| POST | `/profiles` | Multipart `name` và một hoặc nhiều tệp `photos` |
| POST | `/profiles/{id}/samples` | Multipart gồm các tệp `photos` bổ sung |
| PATCH | `/profiles/{id}` | JSON `{"name": "Tên mới"}` |
| DELETE | `/profiles/{id}` | Xóa hồ sơ và toàn bộ mẫu |
| POST | `/search` | Multipart gồm một tệp `photo`, trả trạng thái `matched`, `unknown` hoặc `empty` |

## Lưới điểm mốc khuôn mặt (`face_mesh.py`)

[MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) ước lượng 478 điểm mốc trên khuôn mặt (script dòng lệnh tùy chọn, tách biệt khỏi ứng dụng desktop):

```powershell
.\.venv\Scripts\python face_mesh.py examples/s1-9.png examples/s1-9-mesh.png --graph examples/s1-9-mesh.json
```

Script dùng `face_landmarker.task` cạnh `face_mesh.py` (hoặc chỉ định bằng `--model`).

## Bộ dữ liệu ORL và kiểm thử (`app.py`, `unittest`)

Bộ ORL do Olivetti Research Laboratory (AT&T Laboratories Cambridge) cung cấp gồm 40 người, mỗi người 10 ảnh xám 92 × 112 pixel (`faces.sqlite3`: ảnh 1–8 thuộc nhóm `gallery`, ảnh 9–10 thuộc nhóm `test`).

```powershell
.\.venv\Scripts\python app.py predict examples/s1-9.png
.\.venv\Scripts\python app.py test
.\.venv\Scripts\python app.py evaluate-search
.\.venv\Scripts\python -m unittest discover -v
```

- `test`: đánh giá phân loại tuyến tính (ridge regression trên vector ArcFace 512 chiều) cho 40 người ORL trên 80 ảnh kiểm thử.
- `evaluate-search`: đăng ký mẫu của 20 người (`s1`–`s20`) rồi tra cứu bằng 40 ảnh giữ riêng của họ và 40 ảnh của 20 người lạ (`s21`–`s40`) tại ngưỡng mặc định `0,35`.
- `unittest discover`: chạy kiểm thử tự động cho xác thực quản trị (`test_auth`), vòng đời hồ sơ (`test_gallery`) và bộ nhận diện (`test_recognition`).
