# Techman TM20S trong Isaac Sim

Nhấp đúp vào một trong hai file ở thư mục dự án để mở cùng scene `scenes/TM20S.usd`.

| Isaac Sim | Isaac Lab | File chạy | Thư mục môi trường |
|---|---|---|---|
| 6.2.0 | v3.0.0 | `Open-TM20S-6.2.0.bat` | `D:\IssacSim\Lab300\.venv` |
| 6.0.1 | v3.0.0-beta2.patch1 | `Open-TM20S.bat` | `D:\IssacSim\env_isaaclab` |

File USD đã chứa mesh và vật liệu. Chọn camera `/World/Overview` để xem toàn cảnh hoặc chuyển sang **Perspective** để xoay góc nhìn tự do.

Bấm **Play** để giữ tư thế ban đầu. Muốn thử một khớp trong mô phỏng, chọn `/World/TM20S/Joints/joint_1` rồi thay đổi nhẹ **Drive → Angular → Target Position** (độ). Bấm **Stop** để dừng mô phỏng.

- Đơn vị mét, trục Z hướng lên, đế cố định tại gốc tọa độ. Điểm gắn dụng cụ nằm ở `/World/TM20S/link_6/flange`.
- Tư thế hiển thị theo thứ tự J1–J6 là `[0, -23, 112, 1, 80, 0]` độ. Scene chưa có quỹ đạo tự động, người hay dụng cụ.
- Mô hình danh định lấy từ `tm2_ros2/tm_description`. Các hình va chạm dùng bao lồi của từng mesh STL. Hệ số điều khiển khớp được chọn để xem mô phỏng, chưa hiệu chỉnh theo robot thực.

## Dựng lại và kiểm tra

Chạy `.\Open-TM20S-6.2.0.bat --check` từ PowerShell tại `D:\Safety-Robot` để kiểm tra 6 khớp sau 3 giây PhysX và lưu ảnh `scenes/TM20S-6.2.0.png`. Lần chạy đầu có thể mất vài phút để biên dịch shader.

Môi trường mới dùng Python 3.12, PyTorch 2.11.0+cu130 và mã nguồn tại tag `v3.0.0`. Gói lõi `isaaclab` của tag này có số phiên bản riêng là `28.0.0`. Để giữ cấu hình đã kiểm tra, dùng trực tiếp `D:\IssacSim\Lab300\.venv\Scripts\python.exe`. Lệnh `uv sync` có thể khôi phục các phiên bản trong `uv.lock`, bao gồm NumPy 2.5.1 không tương thích với Numba 0.64.0.

Trên Windows, sau khi cài theo `uv.lock` với `--extra isaacsim`, môi trường này dùng NumPy 2.3.1, pywin32 306 và thay `onnxruntime` bằng `onnxruntime-gpu` 1.26.0. Hai cảnh báo của `uv pip check` về `fsspec` 2026.6.0 và `urllib3` 2.8.0 là do các mục `override-dependencies` trong `Lab300/pyproject.toml`.

### Dựng lại bằng môi trường 6.0.1

Chạy trong PowerShell tại `D:\Safety-Robot`. Lệnh dựng lại sẽ ghi đè file USD. Nếu đã sửa scene, dùng **Save As** để lưu bản riêng trước.

```powershell
$python = 'D:\IssacSim\env_isaaclab\Scripts\python.exe'
& $python scripts\build_tm20s.py
& $python scripts\scene.py --check
```

## Scene công trường lắp cốp pha (`FormworkSite.usd` — PROXY)

Phát triển từ cánh tay TM20S theo `Isaac-Sim-Formwork-Simulation.md` (hệ Z-up, đơn vị SI, gốc `(0, 0, 0)` tại trung điểm mặt lồng thép sát vị trí đặt tấm cuối, `+X` dọc mặt lồng thép về phía đầu đánh dấu, `+Y` hướng ra lối tiếp cận):

- Mở trực tiếp bằng `Open-FormworkSite-6.2.0.bat` (hoặc `Open-FormworkSite.bat` cho 6.0.1).
- Chạy `.\Open-FormworkSite-6.2.0.bat --check` để kiểm tra 6 khớp TM20S + giác hút, độ ổn định tấm cốp pha trong 3 giây PhysX và xuất 3 ảnh kiểm tra (`FormworkSite-Overview.png`, `FormworkSite-TopDown.png`, `FormworkSite-CloseUp.png`).
- Dựng lại USD và manifest thông số/tọa độ (`scenes/FormworkSite_manifest.json`):
  ```powershell
  & 'D:\IssacSim\Lab300\.venv\Scripts\python.exe' scripts\build_formwork_scene.py
  ```
- Các tài sản mô phỏng thay thế (đế, bàn cấp tấm, lồng thép, đồ gá giữ độc lập, tấm cốp pha, giác hút 4 chén, LiDAR/camera chiều sâu, công nhân 1,80 m & dụng cụ) đều được gắn nhãn `PROXY` trong thuộc tính USD và file manifest.
