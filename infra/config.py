import os


GEMINI_API_KEY = os.getenv("EMOTION_AGENT_AI")
GEMINI_MODEL = os.getenv("EMOTION_AGENT_MODEL", "gemini-3.5-flash-lite")
SERVER_PORT = int(os.getenv("SERVER_PORT", "7860"))