# Dice AI Research API

Python service thực hiện vòng nghiên cứu định kỳ: thu thập toàn bộ lịch sử API, phân tích chuỗi và vị trí xúc xắc, gửi lịch sử cho MEOAI để đề xuất giả thuyết/thuật toán, kiểm tra ứng viên bằng bộ diễn giải an toàn và walk-forward, ghi dự đoán vào ledger rồi xuất báo cáo JSON. Không lưu bản ghi vòng thô vào knowledge base.

## API

- `GET /report`: chỉ trả JSON kết quả nghiên cứu thuật toán, gồm định nghĩa đề xuất bởi AI, metrics walk-forward, kiểm định, dự đoán ledger và ứng viên tốt nhất.
- `GET /report?summary=true`: cùng schema nghiên cứu thuật toán, bỏ hàng đợi cùng log-loss chi tiết theo từng kỳ.
- `GET /health`: health check cho Render.
- `GET /api/algorithms`: danh mục thuật toán, hỗ trợ `?status=PROMISING&limit=20`.
- `GET /api/experiments`: kết quả walk-forward gần đây.
- `GET /api/knowledge`: sự kiện nghiên cứu đã lưu.
- `GET /api/scientist/status`: trạng thái và chủ đề nghiên cứu kế tiếp.
- `GET /api/predictions`: sổ dự đoán khóa trước kết quả; thêm `?pending=true` để lấy dự đoán chưa chấm.
- `GET /api/experiment-queue`: hàng đợi thí nghiệm, trạng thái chạy/dở và kết quả.

`/report` trả HTTP 503 với `{"error":"report_not_ready"}` cho đến khi chu kỳ nghiên cứu đầu tiên hoàn tất. Endpoint hiện không yêu cầu xác thực.
Worker liên tục lấy lại toàn bộ danh sách mà API trả về theo `INTERVAL_SECONDS` (mặc định 300 giây, tối thiểu 60; tính theo thời điểm bắt đầu chu kỳ). Các phân tích lịch sử nội bộ dùng để nghiên cứu, nhưng `/report` chỉ xuất kết quả nghiên cứu thuật toán dưới dạng JSON: đề xuất, định nghĩa, kết quả đánh giá/kiểm định, dự đoán khóa và trạng thái ứng viên. Nếu upstream API phân trang thì cần cấu hình cách phân trang theo tài liệu API; worker không tự suy đoán trang.

AI gửi toàn bộ lịch sử đã xác thực đến MEOAI mỗi chu kỳ, tự nêu phát hiện/giả thuyết/tình huống và đề xuất ứng viên thuật toán dưới dạng JSON. Các chu kỳ sau cũng đưa vào prompt định nghĩa, giả thuyết/cơ sở phát hiện và kết quả/status của tối đa 100 thí nghiệm trước đó, để AI tự kiểm lại suy luận cũ, tránh ứng viên yếu/trùng và phát triển công thức mới. Đây là học qua lịch sử và phản hồi prompt; MEOAI inference API không được dùng để fine-tune/cập nhật trọng số mô hình. AI là nguồn duy nhất tạo ứng viên nghiên cứu và chỉ được gửi `python_formula`; công thức dùng grammar toán học an toàn, không thực thi Python tùy ý. Theoretical/uniform chỉ là baseline cố định để so sánh, không phải thuật toán nghiên cứu AI. AI có thể kết hợp biểu thức mới từ các biến dữ liệu như `historical`, `recent`, `transition` và phép toán/hàm toán học được cho phép. Mọi ứng viên phải qua validation, walk-forward cùng kiểm định độc lập. Nếu model chưa cấu hình hoặc API lỗi, hệ thống không tự thay bằng các thuật toán nghiên cứu dựng sẵn.
Bộ đánh giá vẫn giữ các family cũ để tương thích dữ liệu/thí nghiệm trước đây, nhưng worker không tự sinh chúng thành ứng viên mới. Worker chỉ gửi công thức do AI tạo qua bộ kiểm tra an toàn, walk-forward, holdout theo thời gian và kiểm định độc lập. Hệ thống cũng hỗ trợ phân tích sai dự đoán, phát hiện dịch phân phối, hàng đợi thí nghiệm và prediction ledger. Worker đối chiếu ledger ngay sau khi lấy dữ liệu mỗi chu kỳ; dự đoán chưa có kết quả được giữ pending và thử lại ở chu kỳ kế tiếp. Kết quả được ghi một lần cùng Log Loss, Brier Score, accuracy và thời điểm chấm; xác suất dự đoán đã khóa không bị sửa. Các thuật toán `ELIMINATED` ngừng dự đoán và không được đưa về làm parent.
Model MEOAI có thể đề xuất giả thuyết và biểu thức toán học `python_formula` mới trong ngôn ngữ công thức an toàn. Các family thuật toán viết sẵn không được chấp nhận làm ứng viên AI. Mọi đề xuất vẫn phải qua validation xác suất, đăng ký deduplicated và walk-forward evaluation; model không tự công nhận chiến thắng.
Hướng dẫn vai trò và nội dung nghiên cứu được nạp từ [`ai_research_instructions.md`](./ai_research_instructions.md) trước mỗi lần gọi MEOAI; file này quy định phân tích cầu Tài/Xỉu, tổng, kép, mặt xúc xắc theo vị trí, chuỗi và chuẩn JSON đầu ra.
Hypothesis engine báo kiểm định chi-square cho tổng điểm và mặt xúc xắc, exact binomial hai phía cho ba xúc xắc cùng mặt, đồng thời cảnh báo khi expected counts thấp. Log-loss ứng viên được so sánh ghép cặp với baseline lý thuyết trước hiệu chỉnh Benjamini–Hochberg.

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
- `MEOAI_API_KEY` API key của MEOAI (cấu hình bằng secret/environment variable, không commit vào mã nguồn; để trống thì bỏ qua AI)
- `MEOAI_BASE_URL` mặc định `https://api.meoai.top/v1`
- `MEOAI_MODEL` mặc định `z-ai/glm-5.3-flash-jb`
- `MEOAI_AUTH_MODE` mặc định `bearer` theo cấu hình Claude Code; đặt `api-key` nếu API yêu cầu header `x-api-key`
- `INTERVAL_SECONDS` mặc định 300, tối thiểu 60
- `PORT` cổng HTTP, mặc định 10000
- `KNOWLEDGE_FILE` mặc định `data/knowledge.json`
- `REPORT_FILE` mặc định `data/latest_report.json`
- `DATABASE_PATH` mặc định `data/research_scientist.db`
- `MAX_EXPERIMENTS_PER_CYCLE` mặc định 20, từ 3 đến 100 (dành chỗ cho 2 baseline và ít nhất 1 công thức AI)
- `ALGORITHM_MIN_TRAIN` mặc định 30

## Deploy Render

Repository có sẵn `render.yaml` để tạo **Web Service** cho API. Tạo Blueprint trên Render từ repository này; cấu hình `MEOAI_API_KEY` trong mục Environment/Secrets của Render. Nếu tạo service thủ công, để `Root Directory` trống và dùng:

- Build Command: `pip install -r dice_ai_research/requirements.txt`
- Start Command: `python dice_ai_research/worker.py`

Blueprint đặt `KNOWLEDGE_FILE`, `REPORT_FILE` và database SQLite vào thư mục `data/` có thể ghi. Các file ở đây có thể mất khi deploy/restart. Để lưu bền vững, gắn Persistent Disk tại `/var/data`, rồi đặt `KNOWLEDGE_FILE=/var/data/knowledge.json`, `REPORT_FILE=/var/data/latest_report.json` và `DATABASE_PATH=/var/data/research_scientist.db`.

Nếu đường dẫn cấu hình không ghi được, worker ghi cảnh báo và tự chuyển riêng file đó về `data/` để tiếp tục chạy; dữ liệu ở fallback có thể mất khi deploy/restart. Nếu cả thư mục fallback cũng không ghi được, worker báo lỗi thay vì bỏ qua.

Lấy URL public của service trên Render và thêm `/report`, ví dụ `https://<service>.onrender.com/report`.

## Giới hạn quan trọng

Collector xử lý toàn bộ bản ghi trong **một response** API. Nếu API giới hạn số bản ghi hoặc phân trang, cần bổ sung cách gọi trang tiếp theo theo tài liệu thực tế của API; code không tự đoán tham số phân trang. Kiểm tra thứ tự bản ghi trong API, đặc biệt khi `update_at` thiếu/không parse được. Phân tích thống kê không chứng minh kết quả xúc xắc có thể dự đoán; cần kiểm định ngoài mẫu và hiệu chỉnh kiểm định nhiều lần. Model có thể đề xuất giả thuyết và cấu trúc declarative an toàn, nhưng không thay thế bộ kiểm định.
