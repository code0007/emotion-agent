import tempfile
from gtts import gTTS


def synthesize_speech(text: str) -> str | None:
    if not text or not text.strip():
        return None
    try:
        lang = "hi" if any("\u0900" <= ch <= "\u097F" for ch in text) else "en"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tmp.close()
        gTTS(text=text, lang=lang).save(tmp.name)
        return tmp.name
    except Exception as exc:
        print(f"[TTS fallback] {exc}")
        return None