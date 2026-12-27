import inspect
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

DARK_THEME = gr.themes.Base().set(
    body_background_fill="#0b1115",
    body_text_color="#edf5f3",
    body_text_color_subdued="#9aadaa",
    background_fill_primary="#121b20",
    background_fill_secondary="#172329",
    block_background_fill="#121b20",
    block_label_background_fill="#172329",
    block_label_text_color="#edf5f3",
    block_border_color="#26363c",
    input_background_fill="#0e171b",
    input_border_color="#34484e",
    button_primary_background_fill="#72dfc1",
    button_primary_text_color="#09201a",
    button_secondary_background_fill="#172329",
    button_secondary_text_color="#edf5f3",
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
        return "", None, chat_history, mood_history, service.detect_shift(mood_history), "", "en"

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
    return "", None, chat_history, mood_history, service.detect_shift(mood_history), result.reply, result.lang


def update_visuals_and_audio(last_reply_text: str, last_lang: str, mood_history: list, auto_voice: bool):
    """Update emotion visuals and generate an optional spoken reply."""
    latest_scores = mood_history[-1]["scores"] if mood_history else {}
    audio_file = synthesize_speech(last_reply_text, last_lang) if (auto_voice and last_reply_text) else None
    return (
        build_emotion_ring(latest_scores),
        build_mood_chart(mood_history),
        gr.update(value=audio_file, visible=bool(audio_file)),
        gr.update(visible=bool(audio_file)),
    )


def clear_audio_reply():
    return gr.update(value=None, visible=False), gr.update(visible=False)


def clear_session():
    return (
        "", None, [], [],
        build_emotion_ring({}),
        build_mood_chart([]),
        "Mood Trend: *Session cleared.*",
        gr.update(value=None, visible=False),
        gr.update(visible=False),
        "", "en", "*Click **✨ Summary** above for your emotional recap.*",
    )


with gr.Blocks(
    title="EMO AI — Emotion Understanding Agent",
    elem_id="emotion-app",
) as demo:
    mood_state = gr.State([])
    last_reply_state = gr.State("")
    last_lang_state = gr.State("en")

    # Compact Responsive Header Bar
    with gr.Row(elem_classes="top-header"):
        with gr.Column(scale=3, min_width=200):
            gr.Markdown(
                "<div class='brand-title'>✨ EMO AI</div>"
                "<div class='brand-sub'>A thoughtful space for English, Hindi &amp; Hinglish</div>"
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
        with gr.Column(scale=7, min_width=280, elem_classes=["glass-panel", "chat-column"]):
            gr.Markdown(
                "<div class='section-label'>YOUR CONVERSATION</div>"
                "<div class='chat-heading'>Talk it through</div>"
                "<div class='chat-caption'>Share what is on your mind. This is a space to reflect, not a diagnosis.</div>",
                elem_classes="chat-intro",
            )
            chatbot_options = {"elem_id": "chat-window", "show_label": False}
            if "type" in inspect.signature(gr.Chatbot).parameters:
                chatbot_options["type"] = "messages"
            chatbot = gr.Chatbot(**chatbot_options)
            shift_banner = gr.Markdown(
                "Mood Trend: *Send a message or voice note to begin.*",
                elem_classes="shift-pill",
            )

            with gr.Row(elem_classes="input-dock"):
                text_input = gr.Textbox(
                    placeholder="Write what is on your mind...",
                    show_label=False,
                    lines=1,
                    scale=8,
                    min_width=0,
                    container=False,
                )

                send_btn = gr.Button("Send ➤", elem_id="send-btn", scale=1, min_width=96)

            with gr.Row(elem_classes="voice-input-row"):
                gr.Markdown(
                    "<div class='voice-title'>Prefer speaking?</div>"
                    "<div class='voice-caption'>Record a voice note or upload audio</div>",
                    elem_classes="voice-input-copy",
                )
                audio_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    format="wav",
                    show_label=False,
                    elem_id="voice-input",
                    scale=1,
                    min_width=220,
                )

            with gr.Row(elem_classes="audio-row"):
                auto_voice = gr.Checkbox(value=True, label="Speak replies", scale=1, min_width=140)
                audio_output = gr.Audio(
                    elem_id="audio-reply",
                    show_label=False,
                    type="filepath",
                    autoplay=True,
                    scale=3,
                    min_width=200,
                    visible=False,
                )
                clear_audio_btn = gr.Button(
                    "Clear voice reply",
                    elem_id="clear-audio-btn",
                    size="sm",
                    visible=False,
                )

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
            outputs=[text_input, audio_input, chatbot, mood_state, shift_banner, last_reply_state, last_lang_state],
        ).then(
            fn=update_visuals_and_audio,
            inputs=[last_reply_state, last_lang_state, mood_state, auto_voice],
            outputs=[ring_plot, mood_plot, audio_output, clear_audio_btn],
        )

    clear_audio_btn.click(
        fn=clear_audio_reply,
        outputs=[audio_output, clear_audio_btn],
    )

    clear_btn.click(
        fn=clear_session,
        outputs=[
            text_input, audio_input, chatbot, mood_state,
            ring_plot, mood_plot, shift_banner, audio_output, clear_audio_btn,
            last_reply_state, last_lang_state, summary_box,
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
        head=VIEWPORT_HEAD,
        theme=DARK_THEME,
    )