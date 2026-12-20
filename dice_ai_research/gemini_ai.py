import os
from google import genai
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

ĐÁNH GIÁ BASELINE:
{evaluation}

Hãy trả lời tiếng Việt, gồm: (1) phát hiện mô tả, (2) giả thuyết cần kiểm định, (3) phương pháp kiểm định phù hợp, (4) nguy cơ overfitting/kiểm định nhiều lần, (5) kết luận thận trọng. Không khẳng định có quy luật dự đoán được nếu chưa có kiểm định ngoài mẫu. Không tự tạo số liệu."""
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return response.text or "Gemini không trả về nội dung."
