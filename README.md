# Emotion Understanding AI Agent

A Python and Gradio app for exploring emotions in text and speech. It detects seven emotions—joy, sadness, anger, fear, surprise, disgust, and neutral—and provides conversational replies, confidence scores, and a per-session mood timeline.

## Features

- Chat UI with live emotion scores and a mood timeline.
- Four reply styles: Empathetic Listener, Motivational Coach, Calm Problem-Solver, and Witty Friend.
- Session recap and a mood-shift summary.
- Voice recording or audio upload, with multilingual transcription and optional voice-tone analysis.
- Spoken replies using text-to-speech.
- Optional Gemini integration for multilingual emotion analysis, contextual replies, and session recaps.

Without a Gemini API key, the app uses its local English emotion classifier and built-in replies. Voice transcription uses Whisper; voice-tone analysis is an additional model and falls back to transcript-based emotion scores if unavailable.

## Run in GitHub Codespaces

1. Create a Codespace for this repository.
2. The devcontainer installs the Python requirements and `ffmpeg`, then forwards port `7860`.
3. In the Codespaces terminal, start the web app:

   ```bash
   python app.py
   ```

4. Open the forwarded port **7860** when Codespaces prompts you.

To run the terminal interface instead:

```bash
python emotion_agent.py
```

## Run locally

Python 3.11 is used by the devcontainer. Audio decoding requires the system `ffmpeg` executable in addition to the Python packages.

On Debian or Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Then open [http://localhost:7860](http://localhost:7860). To use the CLI instead, run `python emotion_agent.py`.

## Optional Gemini API key

The Gemini API key is optional. Create one in [Google AI Studio](https://aistudio.google.com/app/apikey), then set it in the environment **before starting** the app:

```bash
export EMOTION_AGENT_AI="your-api-key"
python app.py
```

For Codespaces, configure a Codespaces secret named `EMOTION_AGENT_AI`, then restart the app so the secret is available to its process. Do not commit API keys or put them in source files.

The app defaults to the `gemini-3.5-flash-lite` model. When Gemini is enabled, message text and relevant conversation history are sent to Gemini for analysis and replies; audio is transcribed locally before the transcript is sent. Spoken replies use gTTS, which sends reply text to Google’s text-to-speech service.

## Dependencies

Python packages are listed in [`requirements.txt`](./requirements.txt). `ffmpeg` is a system dependency used by Whisper to decode audio files; it is installed automatically in the provided devcontainer.
