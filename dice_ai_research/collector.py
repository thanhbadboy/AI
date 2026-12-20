import requests
from config import API_URL, API_TOKEN, REQUEST_TIMEOUT


def fetch_records():
    headers = {"Accept": "application/json"}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    response = requests.get(API_URL, headers=headers, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "rounds", "results", "items"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ValueError("API response không chứa danh sách vòng hợp lệ")
