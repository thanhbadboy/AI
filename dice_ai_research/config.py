import os

API_URL = os.getenv("API_URL", "https://apiii-iwn2.onrender.com/api/rounds")
API_TOKEN = os.getenv("API_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
INTERVAL_SECONDS = max(60, int(os.getenv("INTERVAL_SECONDS", "300")))
REQUEST_TIMEOUT = max(5, int(os.getenv("REQUEST_TIMEOUT", "30")))
KNOWLEDGE_FILE = os.getenv("KNOWLEDGE_FILE", "data/knowledge.json")
REPORT_FILE = os.getenv("REPORT_FILE", "data/latest_report.json")
MAX_HISTORY = max(10, int(os.getenv("MAX_HISTORY", "500")))
DATABASE_PATH = os.getenv("DATABASE_PATH", "data/research_scientist.db")
MAX_EXPERIMENTS_PER_CYCLE = min(100, max(2, int(os.getenv("MAX_EXPERIMENTS_PER_CYCLE", "20"))))
ALGORITHM_MIN_TRAIN = max(10, int(os.getenv("ALGORITHM_MIN_TRAIN", "30")))
