import gradio as gr
import matplotlib.pyplot as plt
from emotion_agent import EmotionAgent

agent = EmotionAgent()

EMOTION_COLORS = {
    "joy": "#2ecc71",
    "sadness": "#3498db",
    "anger": "#e74c3c",
    "fear": "#9b59b6",
    "surprise": "#f39c12",
    "disgust": "#16a085",
    "neutral": "#95a5a6",
}


def build_mood_chart(history: list):
    """Build a matplotlib line chart of emotion confidence scores over turns."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    if not history:
        ax.text(
            0.5,
            0.5,
            "Send a message to start tracking mood shifts",
            ha="center",
            va="center",
            color="#777777",
        )
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    turns = list(range(1, len(history) + 1))
    emotions = list(EMOTION_COLORS.keys())

    for emo in emotions:
        y_vals = [entry["scores"].get(emo, 0.0) for entry in history]
        ax.plot(
            turns,
            y_vals,
            marker="o",
            label=emo.capitalize(),
            color=EMOTION_COLORS[emo],
            linewidth=2,
        )

    ax.set_title("Emotion Timeline", fontsize=12)
    ax.set_xlabel("Turn")
    ax.set_ylabel("Confidence")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(turns)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8)
    fig.tight_layout()
    return fig


def detect_shift(history: list) -> str:
    """Summarize whether the user's dominant emotion shifted from the previous turn."""
    if len(history) < 2:
        return "Mood shift: *Send another message to compare turns.*"
    prev = history[-2]
    curr = history[-1]
    if prev["emotion"] == curr["emotion"]:
        return (
            f"Mood trend: Staying **{curr['emoji']} {curr['emotion'].upper()}** "
            f"({prev['confidence']:.0%} → {curr['confidence']:.0%})"
        )
    return (
        f"Mood shift detected: **{prev['emoji']} {prev['emotion'].upper()}** → "
        f"**{curr['emoji']} {curr['emotion'].upper()}**"
    )


def handle_message(text: str, chat_history: list, mood_history: list, persona: str):
    if not text or not text.strip():
        return (
            "",
            chat_history,
            mood_history,
            {},
            build_mood_chart(mood_history),
            detect_shift(mood_history),
            None,
        )

    scores = agent.analyze_multilingual(text)
    top_emotion = max(scores, key=scores.get)
    confidence = scores[top_emotion]
    emoji = agent.emojis.get(top_emotion, "💬")
    reply = agent.generate_reply(text, top_emotion, confidence, chat_history=chat_history, persona=persona)

    formatted_reply = f"{emoji} **[{top_emotion.upper()} | {confidence:.0%}]** {reply}"

    chat_history = chat_history + [
        {"role": "user", "content": text},
        {"role": "assistant", "content": formatted_reply},
    ]
    mood_history = mood_history + [
        {
            "text": text,
            "emotion": top_emotion,
            "emoji": emoji,
            "confidence": confidence,
            "scores": scores,
        }
    ]

    audio_reply = agent.speak(reply)
    chart = build_mood_chart(mood_history)
    shift_text = detect_shift(mood_history)
    return "", chat_history, mood_history, scores, chart, shift_text, audio_reply

def handle_voice(audio_path: str, chat_history: list, mood_history: list, persona: str):
    if not audio_path:
        return (
            "",
            chat_history,
            mood_history,
            {},
            build_mood_chart(mood_history),
            detect_shift(mood_history),
            None,
        )

    transcript = agent.transcribe_audio(audio_path)
    if not transcript:
        return (
            "",
            chat_history,
            mood_history,
            {},
            build_mood_chart(mood_history),
            "Audio transcription failed. Check that the recording contains clear speech and that ffmpeg is installed.",
            None,
        )

    text_scores = agent.analyze_multilingual(transcript)
    try:
        voice_scores = agent.analyze_voice_tone(audio_path)
    except Exception as exc:
        print(f"[Voice-tone analysis fallback] {exc}")
        voice_scores = {}
    blended_scores = agent.blend_emotions(text_scores, voice_scores, voice_weight=0.45)

    top_emotion = max(blended_scores, key=blended_scores.get)
    confidence = blended_scores[top_emotion]
    emoji = agent.emojis.get(top_emotion, "💬")

    top_text = max(text_scores, key=text_scores.get)
    top_voice = max(voice_scores, key=voice_scores.get) if voice_scores else "n/a"

    reply = agent.generate_reply(transcript, top_emotion, confidence, chat_history=chat_history, persona=persona)
    formatted_reply = (
        f"{emoji} **[{top_emotion.upper()} | {confidence:.0%}]** {reply}\n\n"
        f"*(Text: {top_text} • Voice tone: {top_voice}"
        f"{' — tone analysis unavailable; using transcript only' if not voice_scores else ''})*"
    )

    chat_history = chat_history + [
        {"role": "user", "content": f"🎤 {transcript}"},
        {"role": "assistant", "content": formatted_reply},
    ]
    mood_history = mood_history + [
        {
            "text": transcript,
            "emotion": top_emotion,
            "emoji": emoji,
            "confidence": confidence,
            "scores": blended_scores,
        }
    ]
    audio_reply = agent.speak(reply)
    chart = build_mood_chart(mood_history)
    shift_text = detect_shift(mood_history)
    return "", chat_history, mood_history, blended_scores, chart, shift_text, audio_reply


def clear_session():
    return "", [], [], {}, build_mood_chart([]), "Mood shift: *Session cleared.*", None


with gr.Blocks(title="Emotion Understanding AI Agent") as demo:
    gr.Markdown(
        "# Emotion Understanding AI Agent\n"
        "Chat below to detect emotions, see live confidence bars, and track mood shifts over time."
    )
    mood_state = gr.State([])

    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Conversation", height=360)
            text_input = gr.Textbox(
                label="Your Message",
                placeholder="Type a message and press Enter...",
                lines=2,
            )
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Or Speak / Upload Audio",
            )
            voice_btn = gr.Button("Transcribe & Analyze Voice")
            with gr.Row():
                submit_btn = gr.Button("Send & Analyze", variant="primary")
                clear_btn = gr.Button("Clear Session")
            shift_banner = gr.Markdown("Mood shift: *Send a message to begin.*")
            audio_output = gr.Audio(
                label="Agent Voice Reply",
                type="filepath",
                autoplay=True,
            )

        with gr.Column(scale=1):
            score_bars = gr.Label(num_top_classes=7, label="Latest Emotion Scores")
            mood_plot = gr.Plot(label="Mood Timeline", value=build_mood_chart([]))
            persona_dropdown = gr.Dropdown(
                choices=list(agent.PERSONAS.keys()),
                value="Empathetic Listener",
                label="Agent Persona",
            )
            summary_btn = gr.Button("Generate Session Summary")
            summary_box = gr.Markdown(label="Session Recap")

    submit_btn.click(
        fn=handle_message,
        inputs=[text_input, chatbot, mood_state, persona_dropdown],
        outputs=[text_input, chatbot, mood_state, score_bars, mood_plot, shift_banner, audio_output],
    )
    text_input.submit(
        fn=handle_message,
        inputs=[text_input, chatbot, mood_state, persona_dropdown],
        outputs=[text_input, chatbot, mood_state, score_bars, mood_plot, shift_banner, audio_output],
    )
    voice_btn.click(
        fn=handle_voice,
        inputs=[audio_input, chatbot, mood_state, persona_dropdown],
        outputs=[text_input, chatbot, mood_state, score_bars, mood_plot, shift_banner, audio_output],
    )
    summary_btn.click(
        fn=agent.summarize_session,
        inputs=[mood_state],
        outputs=[summary_box],
    )
    clear_btn.click(
        fn=clear_session,
        inputs=[],
        outputs=[text_input, chatbot, mood_state, score_bars, mood_plot, shift_banner, audio_output],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)