# ĐỪNG CHỚP MẮT — 3D Containment Escape

Game sinh tồn kinh dị góc nhìn thứ nhất **3D** lấy cảm hứng trực tiếp từ **`SCP: Containment Breach` (SCP-173)**, bám sát 100% yêu cầu đề #16:
> **Thoát khỏi nơi bị sinh vật bí ẩn truy đuổi. Quái vật di chuyển khi người chơi không nhìn hoặc nhắm mắt.**
> Công nghệ: **`Blink Detection`, `Eye Tracking`** (MediaPipe FaceMesh 478 điểm + Iris Tracking 720p HD).

## Cách chơi
Nhấn đúp **`CHAY_GAME.bat`** (hoặc `python main.py`).
- **Di chuyển trong mê cung 3D**: `W/A/S/D` (hoặc mũi tên lên/xuống), xoay góc bằng `←/→` hoặc `Q/E`.
- **Mục tiêu**: Nhặt đủ **Thẻ Từ** phát sáng vàng ở mỗi khu để mở cổng thép **`EXIT`** màu xanh lá phía Bắc và thoát qua cả **3 khu cách ly** (`Khu 1 → Khu 2 → Khu 3`).
- **Luật sống còn (chuẩn 100% đề bài)**:
  - **Mở mắt nhìn thẳng quái vật** (không bị tường chắn) → Quái vật **`ĐÓNG BĂNG` (đứng im tuyệt đối `0.0 m/s`)**.
  - **Chớp mắt / nhắm mắt / mất mặt / liếc mắt sang hướng khác / quay lưng / khuất tường** → Quái vật lập tức **truy đuổi bằng thuật toán BFS** vòng qua tường và góc hành lang!
  - Thanh **`CHỚP MẮT`** giảm dần theo thời gian — hãy chủ động chớp nhanh khi đã nấp sau tường hoặc ở xa.

## Phím hỗ trợ
- `F1`: Bật/tắt bảng **CV Debug** (`EAR`, ngưỡng, `eye_state`, `gaze_x`, `gaze_zone`, `is_seen`, `LOS`, `FOV`).
- `F2`: Bật/tắt xoay góc bằng ánh mắt.
- `F3`: Bật/tắt **AI Tự Chơi** (tự tìm Thẻ Từ, khóa quái và thoát cả 3 khu).
- `M`: Ẩn/hiện Mini-Map.
- `R`: Căn lại tâm mắt về giữa màn hình (chế độ webcam).
- `B` / Chuột trái: Chớp mắt (`--sim`), `C` / Chuột phải: Giữ nhắm mắt (`--sim`).
- `ESC`: Tạm dừng.

## Báo cáo & biểu đồ CV
Cuối ván bấm **`Xuất Log .CSV`**, sau đó chạy:
```powershell
python plot_report.py logs\<file>.csv
```
