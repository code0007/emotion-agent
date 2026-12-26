import json
from google import genai
from google.genai import types
from infra.config import GEMINI_API_KEY, GEMINI_MODEL


class GeminiClient:
    def __init__(self, api_key: str | None = GEMINI_API_KEY, model_name: str = GEMINI_MODEL):
        self.model_name = model_name
        self.api_key = api_key
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None

    @property
    def is_configured(self) -> bool:
        return self.client is not None

    def generate_json(self, prompt: str, temperature: float = 0.85) -> dict:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )
        return json.loads(response.text)

    def generate_audio_json(self, audio_bytes: bytes, mime_type: str, prompt: str, temperature: float = 0.85) -> dict:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )
        return json.loads(response.text)

    def generate_text(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return response.text.strip() if response.text else ""