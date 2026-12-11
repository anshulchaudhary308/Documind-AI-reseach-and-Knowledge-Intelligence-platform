"""Thin provider abstraction so the app runs on Groq or Gemini."""
import json
import re

from app import config


def parse_json(text: str) -> dict:
    """Robustly pull the first JSON object out of an LLM response."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in LLM output: {text[:200]}")
    return json.loads(match.group(0))


class LLM:
    def __init__(self, provider: str | None = None):
        self.provider = provider or config.LLM_PROVIDER
        if self.provider == "groq":
            from groq import Groq
            if not config.GROQ_API_KEY:
                raise RuntimeError("GROQ_API_KEY is not set")
            self.client = Groq(api_key=config.GROQ_API_KEY)
        elif self.provider == "gemini":
            from google import genai
            if not config.GEMINI_API_KEY:
                raise RuntimeError("GEMINI_API_KEY is not set")
            self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        else:
            raise ValueError(f"Unknown LLM_PROVIDER: {self.provider}")

    def generate(self, prompt: str, system: str = "", temperature: float = 0.2,
                 json_mode: bool = False) -> str:
        if self.provider == "groq":
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
            resp = self.client.chat.completions.create(
                model=config.GROQ_MODEL, messages=messages,
                temperature=temperature, **kwargs,
            )
            return resp.choices[0].message.content

        from google.genai import types
        cfg = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=temperature,
            response_mime_type="application/json" if json_mode else None,
        )
        resp = self.client.models.generate_content(
            model=config.GEMINI_MODEL, contents=prompt, config=cfg
        )
        return resp.text

    def generate_json(self, prompt: str, system: str = "") -> dict:
        return parse_json(self.generate(prompt, system, temperature=0.1, json_mode=True))
