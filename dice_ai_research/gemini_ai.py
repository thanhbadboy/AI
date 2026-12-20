import os
import logging
from google import genai
from google.genai.errors import APIError
from config import GEMINI_API_KEY, GEMINI_MODEL


def research_with_gemini(research, hypotheses, evaluation):
    if not GEMINI_API_KEY:
        return "Gemini chưa được bật: chưa cấu hình GEMINI_API_KEY."
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""Bạn là trợ lý nghiên cứu thống kê xúc xắc. Dữ liệu dưới đây là thống kê tổng hợp, không phải dữ liệu từng vòng.

THỐNG KÊ:
{research}

GIẢ THUYẾT:
{hypotheses}

THỬ NGHIỆM VÀ KIỂM CHỨNG:
{evaluation}

Hãy trả lời tiếng Việt ngắn gọn: phát hiện chính; ứng viên nào cải thiện log-loss và Brier score so với cả baseline lý thuyết lẫn uniform; rủi ro overfitting/kiểm định nhiều lần; và bước nghiên cứu tiếp theo. Chỉ gọi kết quả là "đáng thử nghiệm thêm", không gọi là quy luật mới nếu chưa có kiểm định độc lập và hiệu chỉnh kiểm định nhiều lần. Không tự tạo số liệu."""
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return response.text or "Gemini không trả về nội dung."
    except APIError as exc:
        logging.error("Gemini API rejected the request: %s", exc)
        status_code = getattr(exc, "code", None)
        if status_code == 403:
            return (
                "Gemini không khả dụng: project chưa được bật paid tier/billing "
                "hoặc API key không có quyền truy cập. "
                "Vui lòng kiểm tra API key, project và billing tại Google AI Studio."
            )
        return f"Gemini không khả dụng (HTTP {status_code or 'unknown'}): {exc}"
