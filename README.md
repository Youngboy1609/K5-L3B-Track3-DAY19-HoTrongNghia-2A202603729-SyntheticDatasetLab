# LAB 19 · Dataset xếp ca quán cà phê

Model nhận lịch rảnh, kỹ năng và hạn mức của bốn nhân viên giả lập rồi phân công người cho ca mở và ca đóng. Mỗi đề được sinh từ seed và có ít nhất một lịch hợp lệ. Đề chỉ đưa các ràng buộc cho model. Verifier chấp nhận mọi lịch thỏa luật.

## Chạy và kiểm lại

Yêu cầu Python 3.11. Để sinh dữ liệu, đặt `OPENROUTER_API_KEY` trong môi trường hoặc trong `.env` ở gốc repo. Lần chạy chính thức dùng `baidu/ernie-5.5-flash-preview:free` qua OpenRouter sau khi endpoint Gemma ban đầu trả HTTP 429.

```powershell
python -m unittest discover -s tests -v
$env:OPENROUTER_MODEL = 'baidu/ernie-5.5-flash-preview:free'
python run_lab.py generate --output data/runs.jsonl --seed 1900 --tasks 8 --attempts 3
python run_lab.py verify --input data/runs.jsonl
```

Lệnh `verify` chấm lại offline từ đề và output gốc, in số lượt sinh, giữ, loại và lỗi API. `data/accepted.jsonl` chứa các lịch PASS. Để xuất lại tập PASS, thêm `--accepted` và đường dẫn đến một tệp mới. Các mẫu FAIL kèm mã lý do nằm trong `data/runs.jsonl`.

## Verifier và thử lách

Lịch phải đúng cấu trúc JSON và điền mỗi ca đúng một lần. Người được phân công phải rảnh ở ca đó, có kỹ năng nếu làm ca mở, làm tối đa một ca/ngày và nằm trong số ca tối thiểu/tối đa. Test có hai lịch khác nhau cùng hợp lệ trên một đề.

Ca thử lách gửi **đủ bốn dòng** nhưng lặp `D1_OPEN` và bỏ `D1_CLOSE`. Kiểm tra chỉ đếm dòng sẽ cho qua. Verifier đối chiếu ID ca và trả `FAIL` với lý do `duplicate_slot`.

## Kết quả và giới hạn

Batch chính thức trên 8 đề, seed `1900–1907`, có **24 lượt, 18 output, 9 giữ, 9 loại và 6 lỗi HTTP 429**. Tỷ lệ PASS là **9/18 = 50%**. API ghi chi phí $0 cho cả 18 output. Hai mươi bốn lượt logic dùng 31 request HTTP tính cả lần thử lại. [Dữ liệu gốc](data/runs.jsonl) · [Mẫu được giữ](data/accepted.jsonl)

| Seed | Lượt | Mẫu bị loại vì |
|---|---:|---|
| 1900 | 3 | `opening_skill` — ca mở giao cho người thiếu kỹ năng |
| 1902 | 1 | `double_booked` — một người được xếp hai ca cùng ngày |
| 1905 | 3 | `shift_quota` — số ca không nằm trong hạn mức |
| 1907 | 3 | `unavailable` — người được xếp không rảnh ở ca đó |

Chín mẫu giữ có năm cặp đề–lịch riêng biệt. Task dùng bốn nhân viên giả lập, một người mỗi ca và một kỹ năng bắt buộc. Kết quả minh họa việc tuân thủ luật ở quy mô nhỏ và chưa đo mức công bằng hoặc hiệu quả ở lịch thực tế.

AI hỗ trợ viết và kiểm thử qua Codex với subagent GPT-6 Luna. [Rubric](RUBRIC.md) · [Guide của lab](guide/index.html) · [Thông tin nhóm](TEAM.md)
