from dataclasses import dataclass, field

EMOTION_EMOJIS = {
    "joy": "😄",
    "sadness": "😢",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
    "disgust": "🤢",
    "neutral": "😐",
}

EMOTION_COLORS = {
    "joy": "#34d399",       # emerald
    "sadness": "#60a5fa",   # soft blue
    "anger": "#f87171",     # coral red
    "fear": "#a78bfa",      # indigo/violet
    "surprise": "#fbbf24",  # amber
    "disgust": "#2dd4bf",   # teal
    "neutral": "#94a3b8",   # slate
}

PERSONAS = {
    "Empathetic Listener": "Be warm, gentle, and validating. Listen closely and acknowledge their feelings naturally.",
    "Motivational Coach": "Be uplifting, energizing, and action-oriented. Celebrate wins and encourage resilience.",
    "Calm Problem-Solver": "Be grounded, logical, and structured. Acknowledge the emotion briefly, then offer one clear next step.",
    "Witty Friend": "Be light, supportive, and conversational with a subtle touch of humor where appropriate.",
}


@dataclass
class EmotionResult:
    scores: dict[str, float] = field(default_factory=lambda: {e: 0.0 for e in EMOTION_EMOJIS})
    reply: str = ""
    transcript: str = ""
    lang: str = "en"  # "hi" for Hindi/Hinglish, "en" for English

    @property
    def top_emotion(self) -> str:
        return max(self.scores, key=self.scores.get)

    @property
    def confidence(self) -> float:
        return self.scores.get(self.top_emotion, 0.0)

    @property
    def emoji(self) -> str:
        return EMOTION_EMOJIS.get(self.top_emotion, "💬")