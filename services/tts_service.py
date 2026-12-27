import asyncio
import tempfile
import edge_tts

VOICES = {
    "hi": "hi-IN-SwaraNeural",   # Natural Hindi + Hinglish female voice (or "hi-IN-MadhurNeural")
    "en": "en-IN-NeerjaNeural",  # Natural Indian English female voice (or "en-IN-PrabhatNeural")
}


async def _generate_edge_tts(text: str, voice: str, out_path: str):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(out_path)


def synthesize_speech(text: str, lang: str = "en") -> str | None:
    if not text or not text.strip():
        return None
    try:
        voice = VOICES.get(lang, VOICES["en"])
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tmp.close()
        asyncio.run(_generate_edge_tts(text, voice, tmp.name))
        return tmp.name
    except Exception as exc:
        print(f"[TTS fallback] {exc}")
        return None