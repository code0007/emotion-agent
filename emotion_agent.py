from transformers import pipeline


class EmotionAgent:
    def __init__(self):
        print("Loading emotion model (first run may take a moment to download)...")
        self.classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
        )
        self.responses = {
            "joy": "I love that energy! Tell me more about what's going well.",
            "sadness": "I'm sorry you're feeling down. Want to talk about what happened?",
            "anger": "That sounds frustrating. Take a breath—what set this off?",
            "fear": "That sounds stressful or worrying. I'm here to help you think through it.",
            "surprise": "Whoa, sounds unexpected! How are you feeling about it?",
            "disgust": "Ugh, that sounds unpleasant. What happened?",
            "neutral": "Got it. Tell me more whenever you're ready.",
        }

    def analyze(self, text: str):
        scores = self.classifier(text)[0]
        top_emotion = max(scores, key=lambda x: x["score"])
        return top_emotion["label"], top_emotion["score"]

    def respond(self, text: str):
        emotion, confidence = self.analyze(text)
        reply = self.responses.get(emotion, self.responses["neutral"])
        return f"[{emotion.upper()} | {confidence:.0%}] {reply}"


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
