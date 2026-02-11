import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

MAX_HISTORY_TURNS = 20
SUPERVISOR_CHECK_INTERVAL = 3
SIMILARITY_THRESHOLD = 0.85

DATA_PRIVACY_NOTICE = (
    "All conversation data is processed in-memory and not persisted to disk. "
    "No conversation logs are stored. Session data is cleared on server restart. "
    "360° assessment data follows GDPR Article 9 guidelines for sensitive personal data."
)
