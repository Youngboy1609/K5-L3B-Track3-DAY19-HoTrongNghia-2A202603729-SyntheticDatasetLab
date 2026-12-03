# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm `HoTrongNghia`
- Số thành viên 1
- Lớp `L3B`
- Nơi nộp dự kiến là repo Day 19 này.
- Task nhóm chọn là xếp ca cho quán cà phê giả lập bằng model, rồi chấm lịch bằng các ràng buộc xác định.

## Thành viên

Họ tên đầy đủ và MSSV của mọi thành viên. Nhóm một người chỉ điền dòng 1; nhóm hai người để trống dòng 3.

Vai do nhóm tự chia theo hai phần của lab:

- **Environment:** task, `reset` / action / `step`, chỗ model làm việc.
- **Verifier:** code trả PASS hoặc FAIL kèm lý do, và một ca đã thử lừa verifier (kết quả, và cách vá nếu lách được).
- **Dataset và README:** số lượt sinh, số giữ, vài mẫu bị loại kèm lý do, giới hạn còn thiếu.

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Hồ Trọng Nghĩa | 2A202603729 | Environment, verifier, dataset và README |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

Mỗi thành viên tự viết một mục bên dưới (chép mẫu, đổi tiêu đề thành họ tên không dấu và MSSV, ví dụ `## NguyenVanAn-20241234`).

## HoTrongNghia-2A202603729

### Phần việc phụ trách

- Environment và verifier trong `environment.py`.
- Sinh, lọc và đối soát dataset qua `run_lab.py`.

### Đóng góp cụ thể

Model phân công người cho ca mở và ca đóng. Verifier kiểm độ phủ ca, giờ rảnh, kỹ năng mở quán, quy tắc tối đa một ca mỗi ngày và hạn mức ca của từng nhân viên. Ca thử lách dùng lịch có đủ số dòng nhưng kê hai lần cùng một ca và bỏ sót ca khác. Verifier trả `FAIL` với lý do `duplicate_slot`.

Batch chính thức dùng ERNIE qua OpenRouter, ghi 24 lượt gồm 18 output chấm được, 9 PASS, 9 FAIL và 6 lỗi API. Mẫu bị loại và lý do nằm trong `data/runs.jsonl`.

AI hỗ trợ triển khai và kiểm thử qua Codex với subagent GPT-6 Luna.

### Bằng chứng

`python -m unittest discover -s tests -v` chạy test offline, gồm cả ca thử lách verifier. `python run_lab.py verify --input data/runs.jsonl` tính lại số liệu. Xem [README](README.md) để tái lập lần chạy.
