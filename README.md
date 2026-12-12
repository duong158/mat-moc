# matmoc

Matmoc là ứng dụng desktop native (PySide6) tra cứu ảnh chân dung trong danh sách người đã đăng ký. Ứng dụng dùng MediaPipe để tìm điểm mốc, OpenCV SFace để trích đặc trưng khuôn mặt và SQLite để lưu hồ sơ. FastAPI cung cấp giao diện HTTP cục bộ dùng cùng dữ liệu. Dự án cũng có chế độ demo và bộ kiểm thử riêng cho 40 danh tính ORL (s1 đến s40).

## Chạy thử trên Windows

Mở PowerShell tại thư mục dự án. Các lệnh dưới đây dùng Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python desktop.py
```

## Đăng ký và tra cứu

1. Mở **Hồ sơ → Đăng ký người**, nhập tên rồi chọn từ 1 đến 8 ảnh của cùng một người. Mỗi ảnh cần có đúng một khuôn mặt, nặng tối đa 10 MB và có tối đa 25 megapixel. Nếu một ảnh lỗi hoặc trùng tệp đã đăng ký, cả nhóm ảnh sẽ không được lưu.
2. Chọn **Tra cứu ảnh** và dùng một ảnh chân dung khác. Ứng dụng hiển thị tên, mã hồ sơ và điểm tương đồng nếu có mẫu đạt ngưỡng. Ảnh dưới ngưỡng hiện **Không tìm thấy người phù hợp**.
3. Trong **Hồ sơ**, chọn người để thêm ảnh, đổi tên hoặc xóa toàn bộ mẫu của hồ sơ.

Hồ sơ lưu trong `face_profiles.sqlite3` cạnh mã nguồn và vẫn còn khi mở lại ứng dụng. Tệp này chứa tên, vector đặc trưng và dấu vân tay SHA-256 dùng để phát hiện tệp ảnh trùng. Ảnh gốc của hồ sơ không được lưu. Desktop và API dùng cùng tệp này. Có thể đặt biến môi trường `MATMOC_DB` để chọn vị trí khác.

Tra cứu dùng điểm cosine lớn nhất giữa ảnh truy vấn và các ảnh mẫu. Ngưỡng mặc định là 0,45 và điểm hiển thị là độ tương đồng cosine. Mức phù hợp của ngưỡng phụ thuộc tập ảnh và điều kiện chụp.

## API cục bộ

```powershell
.\.venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Mở [Swagger UI](http://127.0.0.1:8000/docs) để gọi API. API dùng cho máy cục bộ và không có xác thực tài khoản.

| Phương thức | Đường dẫn | Dữ liệu |
| --- | --- | --- |
| GET | `/profiles` | Liệt kê hồ sơ và số mẫu |
| POST | `/profiles` | Multipart `name` và một hoặc nhiều tệp `photos` |
| POST | `/profiles/{id}/samples` | Multipart gồm các tệp `photos` bổ sung |
| PATCH | `/profiles/{id}` | JSON `{"name": "Tên mới"}` |
| DELETE | `/profiles/{id}` | Xóa hồ sơ và toàn bộ mẫu |
| POST | `/search` | Multipart gồm một tệp `photo`, trả trạng thái `matched`, `unknown` hoặc `empty` |

## Demo nhanh, luồng video chính và camera

- Khi chạy `python desktop.py`, ứng dụng tự động phát video mẫu [sample-face.mp4](examples/sample-face.mp4) ở khung bên trái, vẽ khung nhận diện thời gian thực và hiển thị ảnh người khớp cùng tên ở khung bên phải.
- Bấm **Mở video** để chọn tệp video khác, **Bật camera** để chuyển sang webcam trực tiếp, hoặc **Đăng ký khung hình** để lưu ngay khuôn mặt đang xuất hiện trên video/camera vào cơ sở dữ liệu.
- Bấm **Tra cứu ảnh** (hoặc chọn trên thanh **Thử nhanh**: `Ảnh s1 (Khớp)`, `Ảnh s2 (Khớp)`, `Người lạ s20 (Từ chối)`) để đối chiếu ảnh tĩnh. Sau khi phân tích ảnh tĩnh, có thể dùng **Lưu PNG** và **Xuất JSON**.

[MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) ước lượng 478 điểm mốc trên khuôn mặt. Lệnh sau tạo ảnh PNG đặt ảnh gốc cạnh ảnh có lưới và xuất tọa độ cùng danh sách cạnh ra JSON.

```powershell
.\.venv\Scripts\python face_mesh.py examples/s1-9.png examples/s1-9-mesh.png --graph examples/s1-9-mesh.json
```

Script dùng `face_landmarker.task` cạnh `face_mesh.py`. Có thể chỉ định đường dẫn khác bằng `--model`. Trong JSON, chỉ số của điểm trong `nodes` là ID dùng trong `edges`. Tọa độ `x` và `y` được chuẩn hóa theo kích thước ảnh, còn `z` là độ sâu tương đối do model ước lượng.

## Dữ liệu và phương pháp

Bộ ORL do Olivetti Research Laboratory (AT&T Laboratories Cambridge) cung cấp. Có 40 người, mỗi người 10 ảnh xám kích thước 92 × 112 pixel. [Kho ảnh gốc của Cambridge](https://www.cl.cam.ac.uk/Research/DTG/attarchive/pub/data/att_faces.zip)

Tệp `faces.sqlite3` có bảng `samples`. Mỗi bản ghi chứa mã người (`person`), số thứ tự ảnh (`shot`), nhóm sử dụng (`split`) và dữ liệu ảnh gốc (`pgm`). Khóa chính là cặp mã người và số thứ tự ảnh. Ảnh số 1–8 thuộc nhóm đối chiếu, ảnh số 9–10 thuộc nhóm kiểm thử. Ảnh ví dụ là bản PNG của ảnh kiểm thử số 9 người s1.

MediaPipe tìm các điểm mốc để căn chỉnh mặt. [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) trích vector 128 chiều từ ảnh đã căn chỉnh. Bộ phân loại tuyến tính có điều chuẩn ridge học từ 320 ảnh mẫu trong SQLite, rồi chọn lớp có điểm cao nhất. Lệnh `test` đánh giá 80 ảnh giữ riêng và tính ảnh không phát hiện được mặt là dự đoán sai.

Để tạo lại dữ liệu, chạy `python app.py prepare` trong môi trường đã cài các thư viện. Lệnh tải tệp ZIP từ Cambridge, xác minh SHA-256 rồi nhập ảnh vào SQLite trong một giao dịch. Nếu đã có ZIP, dùng `python app.py prepare --archive duong-dan/att_faces.zip`.

## Kiểm thử

```powershell
.\.venv\Scripts\python app.py predict examples/s1-9.png
.\.venv\Scripts\python app.py test
.\.venv\Scripts\python app.py evaluate-search
.\.venv\Scripts\python -m unittest -v test_gallery
```

`test` đo phân loại trong 40 người ORL và luôn chọn một mã khi ảnh hợp lệ. `evaluate-search` đăng ký các mẫu của 20 người rồi tra cứu bằng 40 ảnh giữ riêng của họ và 40 ảnh của 20 người còn lại. Kết quả báo số ảnh nhận đúng, nhầm, bỏ sót và số ảnh người lạ bị nhận nhầm tại ngưỡng mặc định. `test_gallery` dùng một SQLite tạm để kiểm tra luồng lưu, mở lại, tra cứu, thêm ảnh, đổi tên và xóa.
