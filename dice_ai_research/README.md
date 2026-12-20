# Dice AI Research API

Python service thực hiện vòng nghiên cứu định kỳ: thu thập và phân tích dữ liệu, tạo giả thuyết, sinh/đột biến ứng viên thuật toán, kết hợp ensemble, kiểm định walk-forward, so sánh baseline, phản biện bằng Gemini, xác minh bằng metrics và lưu kiến thức vào SQLite. API trả về báo cáo JSON mới nhất. Không lưu bản ghi vòng thô vào knowledge base.

## API

- `GET /report`: trả toàn bộ báo cáo gần nhất, gồm `research`, `hypotheses`, `evaluation`, `gemini_report` và metadata.
- `GET /health`: health check cho Render.
- `GET /api/algorithms`: danh mục thuật toán, hỗ trợ `?status=PROMISING&limit=20`.
- `GET /api/experiments`: kết quả walk-forward gần đây.
- `GET /api/knowledge`: sự kiện nghiên cứu đã lưu.
- `GET /api/scientist/status`: trạng thái và chủ đề nghiên cứu kế tiếp.
- `GET /api/predictions`: sổ dự đoán khóa trước kết quả; thêm `?pending=true` để lấy dự đoán chưa chấm.
- `GET /api/experiment-queue`: hàng đợi thí nghiệm, trạng thái chạy/dở và kết quả.

`/report` trả HTTP 503 với `{"error":"report_not_ready"}` cho đến khi chu kỳ nghiên cứu đầu tiên hoàn tất. Endpoint hiện không yêu cầu xác thực.

Thuật toán hiện được biểu diễn bằng cấu hình JSON an toàn (theoretical, uniform, empirical, recency, transition, power transform và ensemble), không thực thi mã Python do AI tự sinh. Hệ thống biến đổi tham số và kết hợp các ứng viên `PROMISING`; ứng viên chỉ được đánh dấu `PROMISING` khi cải thiện cả log-loss và Brier score so với cả baseline lý thuyết lẫn uniform. Đây chưa phải kiểm định độc lập hay hiệu chỉnh kiểm định nhiều lần, nên không tự kết luận có quy luật dự đoán.
Hệ thống cũng hỗ trợ kiểm tra cú pháp/giá trị xác suất trước thử nghiệm, các họ khám phá mới `window_empirical`, `decay_transition` và `window_transition`, holdout theo thời gian, phân tích sai dự đoán, phát hiện dịch phân phối, hàng đợi thí nghiệm và prediction ledger. Ledger lưu dự đoán của kỳ tiếp theo trước kết quả và tự đối chiếu khi bản ghi thật xuất hiện. Các thuật toán `ELIMINATED` ngừng dự đoán và không được đưa về làm parent.
Gemini có thể đề xuất giả thuyết và cấu trúc thuật toán declarative trong một tập family an toàn. Mọi đề xuất vẫn phải qua validation xác suất, đăng ký deduplicated và walk-forward evaluation; Gemini không tự công nhận chiến thắng.

## Chạy local

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python worker.py
```

Mở `http://localhost:10000/report` để lấy JSON báo cáo.

## Biến môi trường

- `API_URL` mặc định `https://apiii-iwn2.onrender.com/api/rounds`
- `API_TOKEN` tùy chọn, chỉ dùng nếu API dữ liệu yêu cầu Bearer token
- `GEMINI_API_KEY` Gemini API key (để trống thì chạy thống kê Python, bỏ qua Gemini)
- `GEMINI_MODEL` mặc định `gemini-3.5-flash-lite`; thay bằng model đang được API key của bạn hỗ trợ nếu cần
- `INTERVAL_SECONDS` mặc định 300, tối thiểu 60
- `PORT` cổng HTTP, mặc định 10000
- `KNOWLEDGE_FILE` mặc định `data/knowledge.json`
- `REPORT_FILE` mặc định `data/latest_report.json`
- `DATABASE_PATH` mặc định `data/research_scientist.db`
- `MAX_EXPERIMENTS_PER_CYCLE` mặc định 20, từ 2 đến 100
- `ALGORITHM_MIN_TRAIN` mặc định 30

## Deploy Render

Repository có sẵn `render.yaml` để tạo **Web Service** cho API. Tạo Blueprint trên Render từ repository này; nhập `GEMINI_API_KEY` khi được yêu cầu. Nếu tạo service thủ công, để `Root Directory` trống và dùng:

- Build Command: `pip install -r dice_ai_research/requirements.txt`
- Start Command: `python dice_ai_research/worker.py`

Blueprint đặt `KNOWLEDGE_FILE`, `REPORT_FILE` và database SQLite vào thư mục `data/` có thể ghi. Các file ở đây có thể mất khi deploy/restart. Để lưu bền vững, gắn Persistent Disk tại `/var/data`, rồi đặt `KNOWLEDGE_FILE=/var/data/knowledge.json`, `REPORT_FILE=/var/data/latest_report.json` và `DATABASE_PATH=/var/data/research_scientist.db`.

Nếu đường dẫn cấu hình không ghi được, worker ghi cảnh báo và tự chuyển riêng file đó về `data/` để tiếp tục chạy; dữ liệu ở fallback có thể mất khi deploy/restart. Nếu cả thư mục fallback cũng không ghi được, worker báo lỗi thay vì bỏ qua.

Lấy URL public của service trên Render và thêm `/report`, ví dụ `https://<service>.onrender.com/report`.

## Giới hạn quan trọng

Collector xử lý toàn bộ bản ghi trong **một response** API. Nếu API giới hạn số bản ghi hoặc phân trang, cần bổ sung cách gọi trang tiếp theo theo tài liệu thực tế của API; code không tự đoán tham số phân trang. Kiểm tra thứ tự bản ghi trong API, đặc biệt khi `update_at` thiếu/không parse được. Phân tích thống kê không chứng minh kết quả xúc xắc có thể dự đoán; cần kiểm định ngoài mẫu và hiệu chỉnh kiểm định nhiều lần. Gemini có thể đề xuất giả thuyết và cấu trúc declarative an toàn, nhưng không thay thế bộ kiểm định.
