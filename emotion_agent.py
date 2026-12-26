import json
import os
import tempfile

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None


class EmotionAgent:
    PERSONAS = {
        "Empathetic Listener": "Be warm, gentle, and validating. Listen closely and acknowledge their feelings naturally.",
        "Motivational Coach": "Be uplifting, energizing, and action-oriented. Celebrate wins and encourage resilience.",
        "Calm Problem-Solver": "Be grounded, logical, and structured. Acknowledge the emotion briefly, then offer one clear next step.",
        "Witty Friend": "Be light, supportive, and conversational with a subtle touch of humor where appropriate.",
    }

    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        self.emojis = {
            "joy": "😄",
            "sadness": "😢",
            "anger": "😠",
            "fear": "😨",
            "surprise": "😲",
            "disgust": "🤢",
            "neutral": "😐",
        }
        self.llm_model = model_name
        self.api_key = os.getenv("EMOTION_AGENT_AI")
        self.client = genai.Client(api_key=self.api_key) if (genai and self.api_key) else None

        if self.client:
            print(f"✅ Fast mode enabled using {self.llm_model}.")
        else:
            print("⚠️ EMOTION_AGENT_AI is NOT set! Set it to enable live LLM replies.")

    def _build_history_block(self, chat_history: list | None) -> str:
        if not chat_history:
            return ""
        recent = chat_history[-6:]  # Last 3 turns keeps prompts compact and fast
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in recent]
        return "Recent conversation:\n" + "\n".join(lines) + "\n\n"

    def respond_single_call(
        self,
        text: str,
        chat_history: list | None = None,
        persona: str = "Empathetic Listener",
    ) -> tuple[dict, str]:
        """Get emotion scores AND a natural, non-repetitive reply in ONE Gemini call (~1s)."""
        if not self.client:
            return {e: 0.0 for e in self.emojis}, "⚠️ EMOTION_AGENT_AI is missing. Please add it to your environment/secrets."

        persona_guide = self.PERSONAS.get(persona, self.PERSONAS["Empathetic Listener"])
        history_block = self._build_history_block(chat_history)

        prompt = (
            f"You are a natural, emotionally intelligent conversational partner. {persona_guide}\n"
            f"{history_block}"
            f"User message: \"{text}\"\n\n"
            "Return ONLY a valid JSON object with these two keys:\n"
            "1. \"scores\": object with float scores (0.0 to 1.0, summing to ~1.0) for "
            "joy, sadness, anger, fear, surprise, disgust, neutral.\n"
            "2. \"reply\": a fresh, natural 1-2 sentence reply in the user's exact language/script "
            "(English, Hindi, or Hinglish). NEVER repeat an earlier reply; if the user repeats themselves, "
            "acknowledge it playfully or ask a fresh follow-up. Do not state raw percentages."
        )
        try:
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.85,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(response.text)
            scores = {emo: float(data["scores"].get(emo, 0.0)) for emo in self.emojis}
            reply = data.get("reply", "").strip()
            return scores, reply
        except Exception as exc:
            print(f"[LLM error] {exc}")
            return {e: 0.0 for e in self.emojis}, f"Sorry, I couldn't process that just now ({exc})."

    def analyze_voice_single_call(
        self,
        audio_path: str,
        chat_history: list | None = None,
        persona: str = "Empathetic Listener",
    ) -> tuple[str, dict, str]:
        """Transcribe audio, detect tone-based emotion, AND generate a reply in ONE Gemini call."""
        if not self.client:
            return "", {e: 0.0 for e in self.emojis}, "⚠️ EMOTION_AGENT_AI is missing."

        persona_guide = self.PERSONAS.get(persona, self.PERSONAS["Empathetic Listener"])
        history_block = self._build_history_block(chat_history)

        prompt = (
            f"You are a natural, emotionally intelligent conversational partner. {persona_guide}\n"
            f"{history_block}"
            "Listen carefully to BOTH the words spoken and the speaker's vocal tone (pitch, pace, sarcasm, warmth).\n"
            "Return ONLY a valid JSON object with these three keys:\n"
            "1. \"transcript\": exact transcript of what the user said.\n"
            "2. \"scores\": object with float scores (0.0 to 1.0, summing to ~1.0) for "
            "joy, sadness, anger, fear, surprise, disgust, neutral.\n"
            "3. \"reply\": a fresh, natural 1-2 sentence reply in the exact same language/script "
            "(English, Hindi, or Hinglish). Never repeat earlier replies."
        )
        try:
            with open(audio_path, "rb") as f:
                audio_bytes = f.read()

            mime_type = "audio/wav" if audio_path.lower().endswith(".wav") else "audio/mp3"
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.85,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(response.text)
            transcript = data.get("transcript", "").strip()
            scores = {emo: float(data["scores"].get(emo, 0.0)) for emo in self.emojis}
            reply = data.get("reply", "").strip()
            return transcript, scores, reply
        except Exception as exc:
            print(f"[Voice LLM error] {exc}")
            return "", {e: 0.0 for e in self.emojis}, f"Could not analyze voice just now ({exc})."

    def summarize_session(self, mood_history: list) -> str:
        if not mood_history:
            return "No messages yet—chat for a few turns to generate a summary."
        if not self.client:
            return "⚠️ EMOTION_AGENT_AI is missing."

        journey = "\n".join(
            f"Turn {i+1}: [{e['emotion'].upper()} | {e['confidence']:.0%}] \"{e['text']}\""
            for i, e in enumerate(mood_history)
        )
        prompt = (
            f"Here is a user's emotional timeline from a chat session:\n{journey}\n\n"
            "Write a brief, warm 2-3 sentence recap of how their mood evolved across the session, "
            "followed by one practical, grounded takeaway."
        )
        try:
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=prompt,
            )
            if response.text:
                return response.text.strip()
        except Exception as exc:
            print(f"[Summary error] {exc}")
        return "Could not generate summary right now—please try again."

    def speak(self, text: str) -> str | None:
        if not gTTS or not text or not text.strip():
            return None
        try:
            lang = "hi" if any("\u0900" <= ch <= "\u097F" for ch in text) else "en"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            tmp.close()
            tts = gTTS(text=text, lang=lang)
            tts.save(tmp.name)
            return tmp.name
        except Exception as exc:
            print(f"[TTS fallback] {exc}")
            return None