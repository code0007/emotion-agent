from pathlib import Path
import gradio as gr
from business.emotion_service import EmotionService
from infra.config import SERVER_PORT
from models.schemas import PERSONAS
from services.chart_service import build_emotion_ring, build_mood_chart
from services.tts_service import synthesize_speech

service = EmotionService()

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"
CUSTOM_CSS = CSS_PATH.read_text(encoding="utf-8")
DARK_THEME = gr.themes.Base().set(
    body_background_fill="#0b0f19",
    body_text_color="#f8fafc",
    body_text_color_subdued="#aab8ca",
    background_fill_primary="#111827",
    background_fill_secondary="#0f172a",
    block_background_fill="#111827",
    block_label_background_fill="#172033",
    block_label_text_color="#e2e8f0",
    block_border_color="#334155",
    input_background_fill="#0f172a",
    input_border_color="#475569",
    button_primary_background_fill="#34d399",
    button_primary_text_color="#0b0f19",
    button_secondary_background_fill="#1e293b",
    button_secondary_text_color="#f8fafc",
)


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


with gr.Blocks(title="EMO AI — Emotion Understanding Agent", elem_id="emotion-app") as demo:
    mood_state = gr.State([])
    last_reply_state = gr.State("")

    # Compact Top Header Bar
    with gr.Row(elem_classes="top-header"):
        with gr.Column(scale=3):
            gr.Markdown(
                "<div class='brand-title'>✨ EMO AI</div>"
                "<div class='brand-sub'>Emotion Understanding Agent • Hindi / Hinglish / English</div>"
            )
        with gr.Column(scale=4):
            persona_dropdown = gr.Radio(
                choices=list(PERSONAS.keys()),
                value="Empathetic Listener",
                show_label=False,
                container=False,
                elem_id="persona-picker",
            )
        with gr.Column(scale=3):
            with gr.Row():
                summary_btn = gr.Button("✨ Summary", size="sm")
                clear_btn = gr.Button("Clear", size="sm")
                gr.Markdown(
                    "<span class='live-status'><span class='live-dot'></span>Live: Connected</span>",
                    elem_classes="status-wrap",
                )

    # Main Workspace
    with gr.Row():
        # Left Column: Chat + Unified Input Dock
        with gr.Column(scale=7, elem_classes=["glass-panel", "chat-panel"]):
            chatbot = gr.Chatbot(
                elem_id="chat-window",
                show_label=False,
                height=410,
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
                    scale=7,
                    container=False,
                )
                audio_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    format="wav",
                    show_label=False,
                    elem_id="voice-input",
                    scale=2,
                )
                send_btn = gr.Button("Send ➤", elem_id="send-btn", scale=1)

            with gr.Row(elem_classes="audio-row"):
                auto_voice = gr.Checkbox(value=True, label="Auto-Voice Reply", scale=1)
                audio_output = gr.Audio(
                    elem_id="audio-reply",
                    show_label=False,
                    type="filepath",
                    autoplay=True,
                    scale=3,
                )

        # Right Column: Emotion Ring + Mood Timeline + Summary
        with gr.Column(scale=3, elem_classes=["glass-panel", "analytics-panel"]):
            with gr.Group(elem_classes="dashboard-card"):
                gr.Markdown("Current Emotion", elem_classes="panel-heading")
                ring_plot = gr.Plot(value=build_emotion_ring({}), show_label=False)

            with gr.Group(elem_classes="dashboard-card"):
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
    demo.launch(
        server_name="0.0.0.0",
        server_port=SERVER_PORT,
        css=CUSTOM_CSS,
        theme=DARK_THEME,
    )