import os
import logging
import json
from google import genai
from google.genai.errors import APIError
from config import GEMINI_API_KEY, GEMINI_MODEL


SUPPORTED_PROPOSAL_FAMILIES = {
    "empirical",
    "recency_weighted",
    "transition",
    "power",
    "weighted_ensemble",
    "window_empirical",
    "decay_transition",
    "window_transition",
}


def propose_algorithms_with_gemini(research, hypotheses, evaluation):
    if not GEMINI_API_KEY:
        return []
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""Bạn là Gemini Research Intelligence cho hệ thống nghiên cứu xác suất xúc xắc.
Hãy đề xuất tối đa 3 giả thuyết thuật toán mới dưới dạng JSON thuần.
Chỉ được dùng các family sau:
{sorted(SUPPORTED_PROPOSAL_FAMILIES)}

Trả đúng JSON array, không markdown:
[{{"name":"...", "family":"...", "definition":{{...}}, "hypothesis":"...", "basis":"..."}}]

Dữ liệu:
THỐNG KÊ: {research}
GIẢ THUYẾT HIỆN CÓ: {hypotheses}
THỬ NGHIỆM: {evaluation}

Giới hạn: family declarative, tham số hữu hạn, không đưa code, không tự công nhận chiến thắng.
Ưu tiên ý tưởng mới hoặc biến thể có cơ sở thống kê, không trùng family."""
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        parsed = json.loads((response.text or "").strip())
        if not isinstance(parsed, list):
            return []
        proposals = []
        for item in parsed[:3]:
            if not isinstance(item, dict):
                continue
            definition = item.get("definition")
            if not isinstance(definition, dict):
                continue
            family = definition.get("family") or item.get("family")
            if family not in SUPPORTED_PROPOSAL_FAMILIES:
                continue
            definition["family"] = family
            proposals.append({
                "name": str(item.get("name", "gemini_novel")).strip(),
                "definition": definition,
                "hypothesis": str(item.get("hypothesis", "")).strip(),
                "basis": str(item.get("basis", "")).strip(),
            })
        return proposals
    except (APIError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logging.warning("Could not obtain Gemini algorithm proposals: %s", exc)
        return []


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
