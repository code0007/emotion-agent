# Emotion Understanding AI Agent

Emotion Understanding AI Agent is an interactive Python and Gradio demo that estimates emotional tone from written messages and speech. It combines emotion classification with supportive replies, voice transcription, and a visual timeline so users can explore how a conversation's detected mood changes over time.

The app recognizes seven categories: **joy, sadness, anger, fear, surprise, disgust, and neutral**. These are model estimates for reflection and conversation—not clinical assessments or diagnoses.

## Features and capabilities

- **Text chat:** Submit a message to see scores for all seven emotions, the top detected emotion, and a conversational reply.
- **Conversation styles:** Choose Empathetic Listener, Motivational Coach, Calm Problem-Solver, or Witty Friend. With Gemini enabled, replies can use recent chat context and match the user's language.
- **Mood tracking:** View emotion confidence scores over turns, see whether the dominant emotion stayed the same or shifted, and generate a recap of the current session. Session history is temporary and can be cleared from the UI.
- **Voice input:** Record through the microphone or upload an audio file. Whisper transcribes speech; when voice-tone analysis is available, the app combines the transcript scores (55%) with the tone estimate (45%). If tone analysis is unavailable, transcript-based scores are used instead.
- **Spoken replies:** Generate an audio version of the reply with gTTS. Hindi text written in Devanagari is sent to Hindi synthesis; other text uses English synthesis.
- **Optional Gemini features:** With an API key, Gemini provides multilingual emotion estimates, context-aware replies, and session recaps. The app defaults to `gemini-3.5-flash-lite`.
- **No-key fallback:** Without Gemini, an English emotion classifier and built-in replies remain available. Whisper transcription and voice-tone analysis use separately downloaded models; these may require their own first-run downloads.

Emotion scores and voice-tone estimates are approximate. Voice-tone classification may be less reliable across languages, accents, recording conditions, and speaking styles.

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
