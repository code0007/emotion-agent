# Emotion Understanding AI Agent (with Gradio UI)

A lightweight Python AI agent that detects 7 human emotions (`joy`, `sadness`, `anger`, `fear`, `surprise`, `disgust`, `neutral`) using `j-hartmann/emotion-english-distilroberta-base`, complete with a Gradio web interface and live emotion score bars.

## Run in GitHub Codespaces

1. Create a new GitHub repository and upload the contents of this folder (including `.devcontainer/`).
2. Click **Code** -> **Codespaces** -> **Create codespace on main**.
3. Codespaces will automatically install the Python dependencies and `ffmpeg` using `.devcontainer/devcontainer.json`, and configure port `7860`.
4. Launch the **Gradio Web Interface**:
   ```bash
   python app.py
   ```
   Codespaces will automatically forward port `7860` and open the web UI in your browser.
5. (Optional) To run the **terminal CLI** version instead:
   ```bash
   python emotion_agent.py
   ```

For a local setup, install `ffmpeg` with your system package manager before installing Python dependencies:
```bash
sudo apt-get install ffmpeg
python -m pip install -r requirements.txt
```