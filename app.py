from pathlib import Path
import gradio as gr
from business.emotion_service import EmotionService
from infra.config import SERVER_PORT
from models.schemas import PERSONAS
from services.chart_service import build_emotion_ring, build_mood_chart
from services.tts_service import synthesize_speech

service = EmotionService()

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"
CUSTOM_CSS = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""

VIEWPORT_HEAD = """
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
"""


def handle_unified_input(text: str, audio_path: str, chat_history: list, mood_history: list, persona: str):
    """Single handler: routes audio if provided, otherwise text (~1-2s)."""
    if audio_path:
        result = service.analyze_voice(audio_path, chat_history, persona)
        user_display = f"🎤 {result.transcript}" if result.transcript else "🎤 *(inaudible audio)*"
        logged_text = result.transcript
    elif text and text.strip():
        result = service.analyze_text(text.strip(), chat_history, persona)
        user_display = text.strip()
        logged_text = text.strip()
    else:
        return "", None, chat_history, mood_history, service.detect_shift(mood_history), ""

    formatted_reply = f"{result.emoji} **[{result.top_emotion.upper()} | {result.confidence:.0%}]** · {result.reply}"
    chat_history = chat_history + [
        {"role": "user", "content": user_display},
        {"role": "assistant", "content": formatted_reply},
    ]
    if logged_text:
        mood_history = mood_history + [{
            "text": logged_text,
            "emotion": result.top_emotion,
            "emoji": result.emoji,
            "confidence": result.confidence,
            "scores": result.scores,
        }]
    return "", None, chat_history, mood_history, service.detect_shift(mood_history), result.reply


def update_visuals_and_audio(last_reply_text: str, mood_history: list, auto_voice: bool):
    """Non-blocking step: updates ring gauge, mood timeline, and optional TTS."""
    latest_scores = mood_history[-1]["scores"] if mood_history else {}
    return (
        build_emotion_ring(latest_scores),
        build_mood_chart(mood_history),
        synthesize_speech(last_reply_text) if (auto_voice and last_reply_text) else None,
    )


def clear_session():
    return (
        "", None, [], [],
        build_emotion_ring({}),
        build_mood_chart([]),
        "Mood Trend: *Session cleared.*",
        None, "", "*Click **✨ Summary** above for your emotional recap.*",
    )


with gr.Blocks(
    title="EMO AI — Emotion Understanding Agent",
    css=CUSTOM_CSS,
    head=VIEWPORT_HEAD,
    theme=gr.themes.Base(),
) as demo:
    mood_state = gr.State([])
    last_reply_state = gr.State("")

    # Compact Responsive Header Bar
    with gr.Row(elem_classes="top-header"):
        with gr.Column(scale=3, min_width=200):
            gr.Markdown(
                "<div class='brand-title'>✨ EMO AI</div>"
                "<div class='brand-sub'>Emotion Understanding Agent • Hindi / Hinglish / English</div>"
            )
        with gr.Column(scale=3, min_width=200):
            persona_dropdown = gr.Dropdown(
                choices=list(PERSONAS.keys()),
                value="Empathetic Listener",
                show_label=False,
                container=False,
            )
        with gr.Column(scale=2, min_width=180):
            with gr.Row(elem_classes="header-actions"):
                summary_btn = gr.Button("✨ Summary", size="sm")
                clear_btn = gr.Button("Clear", size="sm")

    # Main Responsive Workspace
    with gr.Row(elem_classes="main-workspace"):
        # Left Column: Chat + Unified Input Dock
        with gr.Column(scale=7, min_width=280, elem_classes=["glass-panel", "chat-column"]):
            chatbot = gr.Chatbot(
                elem_id="chat-window",
                show_label=False,
                type="messages",
            )
            shift_banner = gr.Markdown(
                "Mood Trend: *Send a message or voice note to begin.*",
                elem_classes="shift-pill",
            )

            with gr.Row(elem_classes="input-dock"):
                text_input = gr.Textbox(
                    placeholder="Speak or type how you feel in English, Hindi, or Hinglish...",
                    show_label=False,
                    lines=1,
                    scale=6,
                    min_width=180,
                    container=False,
                )
                audio_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    format="wav",
                    show_label=False,
                    elem_id="voice-input",
                    scale=3,
                    min_width=180,
                )
                send_btn = gr.Button("Send ➤", elem_id="send-btn", scale=1, min_width=96)

            with gr.Row(elem_classes="audio-row"):
                auto_voice = gr.Checkbox(value=True, label="Auto-Voice Reply", scale=1, min_width=140)
                audio_output = gr.Audio(
                    elem_id="audio-reply",
                    show_label=False,
                    type="filepath",
                    autoplay=True,
                    scale=3,
                    min_width=200,
                )

        # Right Column: Emotion Ring + Mood Timeline + Summary
        with gr.Column(scale=3, min_width=260, elem_classes=["glass-panel", "analytics-column"]):
            with gr.Group(elem_classes="charts-grid"):
                with gr.Column(elem_classes="chart-box"):
                    gr.Markdown("Current Emotion", elem_classes="panel-heading")
                    ring_plot = gr.Plot(value=build_emotion_ring({}), show_label=False)

                with gr.Column(elem_classes="chart-box"):
                    gr.Markdown("Mood Timeline", elem_classes="panel-heading")
                    mood_plot = gr.Plot(value=build_mood_chart([]), show_label=False)

            summary_box = gr.Markdown(
                "*Click **✨ Summary** above for your emotional recap.*",
                elem_classes="summary-card",
            )

    for trigger in (send_btn.click, text_input.submit):
        trigger(
            fn=handle_unified_input,
            inputs=[text_input, audio_input, chatbot, mood_state, persona_dropdown],
            outputs=[text_input, audio_input, chatbot, mood_state, shift_banner, last_reply_state],
        ).then(
            fn=update_visuals_and_audio,
            inputs=[last_reply_state, mood_state, auto_voice],
            outputs=[ring_plot, mood_plot, audio_output],
        )

    clear_btn.click(
        fn=clear_session,
        outputs=[
            text_input, audio_input, chatbot, mood_state,
            ring_plot, mood_plot, shift_banner, audio_output,
            last_reply_state, summary_box,
        ],
    )

    summary_btn.click(
        fn=service.summarize_session,
        inputs=[mood_state],
        outputs=[summary_box],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=SERVER_PORT)