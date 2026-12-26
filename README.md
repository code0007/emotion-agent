# Emotion Understanding AI Agent

A lightweight Python AI agent that detects 7 human emotions (`joy`, `sadness`, `anger`, `fear`, `surprise`, `disgust`, `neutral`) using `j-hartmann/emotion-english-distilroberta-base`.

## Run in GitHub Codespaces

1. Create a new GitHub repository and upload the contents of this folder (including `.devcontainer/`).
2. Click **Code** -> **Codespaces** -> **Create codespace on main**.
3. Codespaces will automatically install `transformers` and `torch` using `.devcontainer/devcontainer.json`.
4. Once the terminal is ready, run:
   ```bash
   python emotion_agent.py
   ```
5. Type any message to see the detected emotion, confidence score, and empathetic reply. Type `quit` to exit.
