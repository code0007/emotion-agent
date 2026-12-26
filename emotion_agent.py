import os
from transformers import pipeline

try:
    from google import genai
except ImportError:
    genai = None


class EmotionAgent:
    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        print("Loading emotion model (first run may take a moment to download)...")
        self.classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
        )
        self.emojis = {
            "joy": "😄",
            "sadness": "😢",
            "anger": "😠",
            "fear": "😨",
            "surprise": "😲",
            "disgust": "🤢",
            "neutral": "😐",
        }
        self.responses = {
            "joy": "I love that energy! Tell me more about what's going well.",
            "sadness": "I'm sorry you're feeling down. Want to talk about what happened?",
            "anger": "That sounds frustrating. Take a breath—what set this off?",
            "fear": "That sounds stressful or worrying. I'm here to help you think through it.",
            "surprise": "Whoa, sounds unexpected! How are you feeling about it?",
            "disgust": "Ugh, that sounds unpleasant. What happened?",
            "neutral": "Got it. Tell me more whenever you're ready.",
        }

        self.llm_model = model_name
        self.api_key = os.getenv("EMOTION_AGENT_AI")
        self.client = genai.Client(api_key=self.api_key) if (genai and self.api_key) else None

        if self.client:
            print(f"LLM replies enabled using {self.llm_model}.")
        else:
            print("EMOTION_AGENT_AI not found — using built-in fallback replies.")

    def analyze_all(self, text: str) -> dict:
        """Return a dict mapping each emotion label to its confidence score."""
        scores = self.classifier(text)[0]
        return {item["label"]: float(item["score"]) for item in scores}

    def analyze_multilingual(self, text: str) -> dict:
        """Detect 7 core emotions in English, Hindi, Hinglish, or regional languages."""
        if not self.client:
            return self.analyze_all(text)

        prompt = (
            f"Analyze the emotional tone of this message (it may be in English, Hindi, Hinglish, or another regional language): \"{text}\"\n"
            f"Return ONLY a JSON object with probability scores (0.0 to 1.0, summing to roughly 1.0) for these exact keys:\n"
            f"joy, sadness, anger, fear, surprise, disgust, neutral\n"
            f"Example: {{\"joy\": 0.85, \"sadness\": 0.0, \"anger\": 0.0, \"fear\": 0.0, \"surprise\": 0.1, \"disgust\": 0.0, \"neutral\": 0.05}}"
        )
        try:
            import json
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=prompt,
            )
            raw = response.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            parsed = json.loads(raw)
            return {emo: float(parsed.get(emo, 0.0)) for emo in self.emojis}
        except Exception as exc:
            print(f"[Multilingual fallback] {exc}")
            return self.analyze_all(text)

    def analyze(self, text: str):
        scores = self.analyze_all(text)
        top_emotion = max(scores, key=scores.get)
        return top_emotion, scores[top_emotion]

    PERSONAS = {
        "Empathetic Listener": "Be warm, gentle, and validating. Listen closely and acknowledge their feelings without rushing to fix things.",
        "Motivational Coach": "Be uplifting, energizing, and action-oriented. Celebrate wins and encourage resilience.",
        "Calm Problem-Solver": "Be grounded, logical, and structured. Acknowledge the emotion briefly, then offer one clear next step.",
        "Witty Friend": "Be light, supportive, and conversational with a subtle touch of humor where appropriate (avoid jokes during sadness or fear).",
    }

    def generate_reply(
        self,
        text: str,
        emotion: str,
        confidence: float,
        chat_history: list | None = None,
        persona: str = "Empathetic Listener",
    ) -> str:
        """Generate a context-aware, empathetic reply using recent chat history and persona."""
        if not self.client:
            return self.responses.get(emotion, self.responses["neutral"])

        persona_guide = self.PERSONAS.get(persona, self.PERSONAS["Empathetic Listener"])

        # Include up to the last 4 turns for conversational memory
        history_block = ""
        if chat_history:
            recent = chat_history[-8:]  # 4 user + 4 assistant messages
            lines = [f"{m['role'].capitalize()}: {m['content']}" for m in recent]
            history_block = "Recent conversation:\n" + "\n".join(lines) + "\n\n"

        prompt = (
            f"You are a conversational AI assistant adopting this persona: {persona_guide}\n"
            f"{history_block}"
            f"Detected current user emotion: {emotion} (confidence: {confidence:.0%}).\n"
            f"Current user message: \"{text}\"\n\n"
            f"Reply in the exact same language/script as the user (e.g., Hindi, Hinglish, or English). "
            f"Respond naturally in 1-2 concise sentences tailored to both the conversation history and their emotion. "
            f"Do not mention the emotion label or percentage explicitly."
        )
        try:
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=prompt,
            )
            if response.text:
                return response.text.strip()
        except Exception as exc:
            print(f"[LLM fallback] {exc}")

        return self.responses.get(emotion, self.responses["neutral"])

    def summarize_session(self, mood_history: list) -> str:
        """Generate a concise recap of the user's emotional journey across the session."""
        if not mood_history:
            return "No messages yet—chat for a few turns to generate a summary."

        journey = "\n".join(
            f"Turn {i+1}: [{e['emotion'].upper()} | {e['confidence']:.0%}] \"{e['text']}\""
            for i, e in enumerate(mood_history)
        )

        if not self.client:
            top = max(set(e["emotion"] for e in mood_history), key=lambda x: sum(1 for e in mood_history if e["emotion"] == x))
            return f"**Session Recap ({len(mood_history)} turns):** Dominant emotion was **{top.upper()}**."

        prompt = (
            f"Here is a user's emotional timeline from a chat session:\n{journey}\n\n"
            f"Write a brief, warm 2-3 sentence recap of how their mood evolved across the session, "
            f"followed by one practical, grounded takeaway."
        )
        try:
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=prompt,
            )
            if response.text:
                return response.text.strip()
        except Exception as exc:
            print(f"[Summary fallback] {exc}")
        return "Could not generate summary right now—please try again."

    def transcribe_audio(self, audio_path: str) -> str:
        """Transcribe voice recordings in English, Hindi, Hinglish, or other languages."""
        if not audio_path:
            return ""
        if not hasattr(self, "asr"):
            print("Loading multilingual Whisper-small model...")
            self.asr = pipeline(
                "automatic-speech-recognition",
                model="openai/whisper-small",
            )
        result = self.asr(audio_path)
        return result.get("text", "").strip()

    def analyze_voice_tone(self, audio_path: str) -> dict:
        """Detect emotion directly from pitch, speed, and vocal tone."""
        if not audio_path:
            return {}
        if not hasattr(self, "ser"):
            print("Loading speech emotion model (tone of voice)...")
            self.ser = pipeline(
                "audio-classification",
                model="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
            )
        raw_scores = self.ser(audio_path)

        # Normalize wav2vec2 labels to match our 7 core emotion labels
        label_map = {
            "angry": "anger",
            "calm": "neutral",
            "disgust": "disgust",
            "fearful": "fear",
            "happy": "joy",
            "neutral": "neutral",
            "sad": "sadness",
            "surprised": "surprise",
        }
        normalized = {emo: 0.0 for emo in self.emojis}
        for item in raw_scores:
            mapped = label_map.get(item["label"].lower(), "neutral")
            normalized[mapped] += float(item["score"])
        return normalized

    def blend_emotions(self, text_scores: dict, voice_scores: dict, voice_weight: float = 0.45) -> dict:
        """Blend text and voice-tone emotion scores into one combined reading."""
        if not voice_scores:
            return text_scores
        text_weight = 1.0 - voice_weight
        blended = {}
        for emo in self.emojis:
            t_val = text_scores.get(emo, 0.0)
            v_val = voice_scores.get(emo, 0.0)
            blended[emo] = (t_val * text_weight) + (v_val * voice_weight)
        return blended

    def speak(self, text: str) -> str | None:
        """Convert reply text to an MP3 audio file for voice playback."""
        if not text or not text.strip():
            return None
        try:
            import tempfile
            from gtts import gTTS

            # Detect Hindi (Devanagari script) automatically; default to English
            lang = "hi" if any("\u0900" <= ch <= "\u097F" for ch in text) else "en"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            tmp.close()
            tts = gTTS(text=text, lang=lang)
            tts.save(tmp.name)
            return tmp.name
        except Exception as exc:
            print(f"[TTS fallback] {exc}")
            return None

    def respond(self, text: str) -> str:
        emotion, confidence = self.analyze(text)
        emoji = self.emojis.get(emotion, "💬")
        reply = self.generate_reply(text, emotion, confidence)
        return f"{emoji} [{emotion.upper()} | {confidence:.0%}] {reply}"


if __name__ == "__main__":
    agent = EmotionAgent()
    print("\nEmotion Agent ready! Type 'quit' to exit.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        print(f"Agent: {agent.respond(user_input)}\n")