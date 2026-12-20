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

Repository có sẵn `render.yaml` để tạo đúng loại **Background Worker**. Tạo Blueprint trên Render từ repository này; nhập `GEMINI_API_KEY` khi được yêu cầu. Nếu tạo service thủ công, để `Root Directory` trống và dùng:

- Build Command: `pip install -r dice_ai_research/requirements.txt`
- Start Command: `python dice_ai_research/worker.py`

Blueprint đặt `KNOWLEDGE_FILE` và `REPORT_FILE` vào thư mục `data/` có thể ghi. File ở đây có thể mất khi deploy/restart. Để lưu bền vững, gắn Persistent Disk tại `/var/data` và đổi hai biến này thành `/var/data/knowledge.json` và `/var/data/latest_report.json`.

Nếu đường dẫn cấu hình không ghi được, worker ghi cảnh báo và tự chuyển riêng file đó về `data/` để tiếp tục chạy; dữ liệu ở fallback có thể mất khi deploy/restart. Nếu cả thư mục fallback cũng không ghi được, worker báo lỗi thay vì bỏ qua.

Khắc phục lỗi deploy thường gặp:

- `PermissionError: ... '/var/data'`: đường dẫn `/var/data` chưa được mount bằng Persistent Disk hoặc mount path không khớp. Gắn disk đúng mount path, hoặc bỏ hai biến môi trường trên để dùng thư mục `data/` mặc định.
- `No open ports detected`: service được tạo nhầm thành **Web Service**. Đổi sang **Background Worker**; worker này không mở cổng HTTP.

## Giới hạn quan trọng

Collector xử lý toàn bộ bản ghi trong **một response** API. Nếu API giới hạn số bản ghi hoặc phân trang, cần bổ sung cách gọi trang tiếp theo theo tài liệu thực tế của API; code không tự đoán tham số phân trang. Kiểm tra thứ tự bản ghi trong API, đặc biệt khi `update_at` thiếu/không parse được. Phân tích thống kê không chứng minh kết quả xúc xắc có thể dự đoán; cần kiểm định ngoài mẫu và hiệu chỉnh kiểm định nhiều lần. Gemini là trợ lý diễn giải, không phải bộ máy tính xác suất.
