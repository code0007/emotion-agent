from infra.gemini_client import GeminiClient
from models.schemas import EMOTION_EMOJIS, PERSONAS, EmotionResult


class EmotionService:
    def __init__(self, llm_client: GeminiClient | None = None):
        self.llm = llm_client or GeminiClient()

    def _history_block(self, chat_history: list | None) -> str:
        if not chat_history:
            return ""
        recent = chat_history[-6:]
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in recent]
        return "Recent conversation:\n" + "\n".join(lines) + "\n\n"

    def _resolve_lang(self, raw_lang: str | None, reply_text: str) -> str:
        if raw_lang in ("hi", "en"):
            return raw_lang
        return "hi" if any("\u0900" <= ch <= "\u097F" for ch in reply_text) else "en"

    def analyze_text(self, text: str, chat_history: list | None, persona: str) -> EmotionResult:
        if not self.llm.is_configured:
            return EmotionResult(reply="⚠️ EMOTION_AGENT_AI is missing. Please add it to your environment/secrets.")

        persona_guide = PERSONAS.get(persona, PERSONAS["Empathetic Listener"])
        prompt = (
            f"You are a natural, emotionally intelligent conversational partner. {persona_guide}\n"
            f"{self._history_block(chat_history)}"
            f"User message: \"{text}\"\n\n"
            "Return ONLY a valid JSON object with three keys:\n"
            "1. \"scores\": float scores (0.0-1.0, summing to ~1.0) for joy, sadness, anger, fear, surprise, disgust, neutral.\n"
            "2. \"reply\": a fresh, natural 1-2 sentence reply in the user's exact language/script "
            "(English, Hindi, or Hinglish). NEVER repeat an earlier reply.\n"
            "3. \"lang\": \"hi\" if the reply is in Hindi or Hinglish, otherwise \"en\"."
        )
        try:
            data = self.llm.generate_json(prompt)
            reply = data.get("reply", "").strip()
            scores = {e: float(data["scores"].get(e, 0.0)) for e in EMOTION_EMOJIS}
            lang = self._resolve_lang(data.get("lang"), reply)
            return EmotionResult(scores=scores, reply=reply, transcript=text, lang=lang)
        except Exception as exc:
            return EmotionResult(reply=f"Sorry, I couldn't process that just now ({exc}).")

    def analyze_voice(self, audio_path: str, chat_history: list | None, persona: str) -> EmotionResult:
        if not self.llm.is_configured:
            return EmotionResult(reply="⚠️ EMOTION_AGENT_AI is missing.")

        persona_guide = PERSONAS.get(persona, PERSONAS["Empathetic Listener"])
        prompt = (
            f"You are a natural, emotionally intelligent conversational partner. {persona_guide}\n"
            f"{self._history_block(chat_history)}"
            "Listen carefully to BOTH the words spoken and vocal tone (pitch, pace, sarcasm, warmth).\n"
            "Return ONLY a valid JSON object with four keys:\n"
            "1. \"transcript\": exact transcript.\n"
            "2. \"scores\": float scores (0.0-1.0, summing to ~1.0) for joy, sadness, anger, fear, surprise, disgust, neutral.\n"
            "3. \"reply\": a fresh, natural 1-2 sentence reply in the exact same language/script "
            "(English, Hindi, or Hinglish). NEVER repeat earlier replies.\n"
            "4. \"lang\": \"hi\" if the reply is in Hindi or Hinglish, otherwise \"en\"."
        )
        try:
            with open(audio_path, "rb") as f:
                audio_bytes = f.read()
            mime_type = "audio/wav" if audio_path.lower().endswith(".wav") else "audio/mp3"
            data = self.llm.generate_audio_json(audio_bytes, mime_type, prompt)
            reply = data.get("reply", "").strip()
            scores = {e: float(data["scores"].get(e, 0.0)) for e in EMOTION_EMOJIS}
            lang = self._resolve_lang(data.get("lang"), reply)
            return EmotionResult(
                scores=scores,
                reply=reply,
                transcript=data.get("transcript", "").strip(),
                lang=lang,
            )
        except Exception as exc:
            return EmotionResult(reply=f"Could not analyze voice just now ({exc}).")

    def summarize_session(self, mood_history: list) -> str:
        if not mood_history:
            return "No messages yet—chat for a few turns to generate a summary."
        if not self.llm.is_configured:
            return "⚠️ EMOTION_AGENT_AI is missing."

        journey = "\n".join(
            f"Turn {i+1}: [{e['emotion'].upper()} | {e['confidence']:.0%}] \"{e['text']}\""
            for i, e in enumerate(mood_history)
        )
        prompt = (
            f"Here is a user's emotional timeline:\n{journey}\n\n"
            "Write a brief, warm 2-3 sentence recap of how their mood evolved, "
            "followed by one practical, grounded takeaway."
        )
        try:
            return self.llm.generate_text(prompt) or "Could not generate summary."
        except Exception as exc:
            return f"Could not generate summary right now ({exc})."

    @staticmethod
    def detect_shift(history: list) -> str:
        if len(history) < 2:
            return "Mood Trend: *Send a message or voice note to start tracking.*"
        prev, curr = history[-2], history[-1]
        if prev["emotion"] == curr["emotion"]:
            return f"Mood Trend: Staying **{curr['emoji']} {curr['emotion'].upper()}** ({prev['confidence']:.0%} → {curr['confidence']:.0%})"
        return f"Mood Trend: Shifting from **{prev['emoji']} {prev['emotion'].upper()}** → **{curr['emoji']} {curr['emotion'].upper()}**"