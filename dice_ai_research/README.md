# Dice AI Research Scientist

Python Background Worker đọc JSON từ API xúc xắc, kiểm tra dữ liệu, tạo thống kê mô tả, giả thuyết và gửi **thống kê tổng hợp** sang Gemini để phản biện nghiên cứu. Không lưu bản ghi vòng thô vào knowledge base.

## Chạy local

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python worker.py
```

## Biến môi trường

- `API_URL` mặc định `https://apiii-iwn2.onrender.com/api/rounds`
- `API_TOKEN` tùy chọn, chỉ dùng nếu API dữ liệu yêu cầu Bearer token
- `GEMINI_API_KEY` Gemini API key (để trống thì chạy thống kê Python, bỏ qua Gemini)
- `GEMINI_MODEL` mặc định `gemini-3.5-flash-lite`; thay bằng model đang được API key của bạn hỗ trợ nếu cần
- `INTERVAL_SECONDS` mặc định 300, tối thiểu 60
- `KNOWLEDGE_FILE` mặc định `data/knowledge.json`
- `REPORT_FILE` mặc định `data/latest_report.json`

## Deploy Render

Tạo Background Worker từ GitHub repository:

- Build Command: `pip install -r requirements.txt`
- Start Command: `python worker.py`

Thêm Environment Variables như trên. Nếu đã gắn Persistent Disk, mount tại `/var/data`, sau đó đặt `KNOWLEDGE_FILE=/var/data/knowledge.json` và `REPORT_FILE=/var/data/latest_report.json`. Nếu không gắn disk, không đặt hai biến này thành `/var/data/...`; để mặc định hoặc đặt lần lượt thành `data/knowledge.json` và `data/latest_report.json`. File trên ổ đĩa tạm của worker có thể mất khi deploy/restart.

## Giới hạn quan trọng

Collector xử lý toàn bộ bản ghi trong **một response** API. Nếu API giới hạn số bản ghi hoặc phân trang, cần bổ sung cách gọi trang tiếp theo theo tài liệu thực tế của API; code không tự đoán tham số phân trang. Kiểm tra thứ tự bản ghi trong API, đặc biệt khi `update_at` thiếu/không parse được. Phân tích thống kê không chứng minh kết quả xúc xắc có thể dự đoán; cần kiểm định ngoài mẫu và hiệu chỉnh kiểm định nhiều lần. Gemini là trợ lý diễn giải, không phải bộ máy tính xác suất.
