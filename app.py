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
    for emo, color in EMOTION_COLORS.items():
        y_vals = [entry["scores"].get(emo, 0.0) for entry in history]
        ax.plot(turns, y_vals, marker="o", label=emo.capitalize(), color=color, linewidth=2)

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
    if len(history) < 2:
        return "Mood shift: *Send another message to compare turns.*"
    prev, curr = history[-2], history[-1]
    if prev["emotion"] == curr["emotion"]:
        return (
            f"Mood trend: Staying **{curr['emoji']} {curr['emotion'].upper()}** "
            f"({prev['confidence']:.0%} → {curr['confidence']:.0%})"
        )
    return (
        f"Mood shift detected: **{prev['emoji']} {prev['emotion'].upper()}** → "
        f"**{curr['emoji']} {curr['emotion'].upper()}**"
    )


def handle_message_fast(text: str, chat_history: list, mood_history: list, persona: str):
    """Step 1 (fast ~1s): update chat, score bars, and shift banner immediately."""
    if not text or not text.strip():
        return "", chat_history, mood_history, {}, detect_shift(mood_history), ""

    scores, reply = agent.respond_single_call(text, chat_history=chat_history, persona=persona)
    top_emotion = max(scores, key=scores.get)
    confidence = scores[top_emotion]
    emoji = agent.emojis.get(top_emotion, "💬")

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
    return "", chat_history, mood_history, scores, detect_shift(mood_history), reply


def handle_voice_fast(audio_path: str, chat_history: list, mood_history: list, persona: str):
    """Step 1 (fast ~1-2s): single native Gemini audio call for transcript + emotion + reply."""
    if not audio_path:
        return "", chat_history, mood_history, {}, detect_shift(mood_history), ""

    transcript, scores, reply = agent.analyze_voice_single_call(
        audio_path, chat_history=chat_history, persona=persona
    )
    if not transcript:
        return "", chat_history, mood_history, scores, "Mood shift: *Could not hear any speech.*", ""

    top_emotion = max(scores, key=scores.get)
    confidence = scores[top_emotion]
    emoji = agent.emojis.get(top_emotion, "💬")

    formatted_reply = f"{emoji} **[{top_emotion.upper()} | {confidence:.0%}]** {reply}"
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
            "scores": scores,
        }
    ]
    return "", chat_history, mood_history, scores, detect_shift(mood_history), reply


def generate_audio_and_chart(last_reply_text: str, mood_history: list):
    """Step 2 (non-blocking): generate TTS audio and redraw chart after reply is already visible."""
    audio_reply = agent.speak(last_reply_text) if last_reply_text else None
    chart = build_mood_chart(mood_history)
    return audio_reply, chart


def clear_session():
    return "", [], [], {}, build_mood_chart([]), "Mood shift: *Session cleared.*", None, ""


with gr.Blocks(title="Emotion Understanding AI Agent") as demo:
    gr.Markdown(
        "# Emotion Understanding AI Agent\n"
        "Fast multimodal emotion detection (~1–2s) with **single-call Gemini analysis**, "
        "**Hindi/Hinglish support**, **persona switching**, **mood timeline**, and **non-blocking voice replies**."
    )
    mood_state = gr.State([])
    last_reply_state = gr.State("")

    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Conversation", height=360)
            text_input = gr.Textbox(
                label="Your Message",
                placeholder="Type in English, Hindi, or Hinglish and press Enter...",
                lines=2,
            )
            with gr.Row():
                submit_btn = gr.Button("Send & Analyze", variant="primary")
                clear_btn = gr.Button("Clear Session")
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                format="wav",
                label="Or Speak / Upload Audio",
            )
            voice_btn = gr.Button("Transcribe & Analyze Voice")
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
        fn=handle_message_fast,
        inputs=[text_input, chatbot, mood_state, persona_dropdown],
        outputs=[text_input, chatbot, mood_state, score_bars, shift_banner, last_reply_state],
    ).then(
        fn=generate_audio_and_chart,
        inputs=[last_reply_state, mood_state],
        outputs=[audio_output, mood_plot],
    )

    text_input.submit(
        fn=handle_message_fast,
        inputs=[text_input, chatbot, mood_state, persona_dropdown],
        outputs=[text_input, chatbot, mood_state, score_bars, shift_banner, last_reply_state],
    ).then(
        fn=generate_audio_and_chart,
        inputs=[last_reply_state, mood_state],
        outputs=[audio_output, mood_plot],
    )

    voice_btn.click(
        fn=handle_voice_fast,
        inputs=[audio_input, chatbot, mood_state, persona_dropdown],
        outputs=[text_input, chatbot, mood_state, score_bars, shift_banner, last_reply_state],
    ).then(
        fn=generate_audio_and_chart,
        inputs=[last_reply_state, mood_state],
        outputs=[audio_output, mood_plot],
    )

    clear_btn.click(
        fn=clear_session,
        inputs=[],
        outputs=[text_input, chatbot, mood_state, score_bars, mood_plot, shift_banner, audio_output, last_reply_state],
    )

    summary_btn.click(
        fn=agent.summarize_session,
        inputs=[mood_state],
        outputs=[summary_box],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)