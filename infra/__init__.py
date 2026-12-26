import os

GEMINI_API_KEY = os.getenv("EMOTION_AGENT_AI")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
SERVER_PORT = int(os.getenv("PORT", "7860"))