"""Swappable LLM provider abstraction.

All LLM-dependent extractors call provider.complete() / provider.vision()
instead of specific APIs. Switch from OpenRouter to local vLLM by changing
one line in providers.yaml.
"""

from __future__ import annotations

import base64
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path

from videointel.schemas.config import ProvidersConfig, ProviderConfig

logger = logging.getLogger(__name__)


class BaseLLMProvider(ABC):
    """Abstract LLM provider that all backends implement."""

    def __init__(self, config: ProviderConfig):
        self.config = config
        self.api_key = os.environ.get(config.api_key_env, "") if config.api_key_env else ""

    @abstractmethod
    def complete(self, prompt: str, system: str = "") -> str:
        """Text completion."""

    @abstractmethod
    def vision(self, prompt: str, image_paths: list[str], system: str = "") -> str:
        """Vision completion with one or more images."""


class OpenAICompatibleProvider(BaseLLMProvider):
    """Works with OpenRouter, OpenAI, local vLLM – anything OpenAI-compatible."""

    def complete(self, prompt: str, system: str = "") -> str:
        from openai import OpenAI

        client = OpenAI(base_url=self.config.api_base, api_key=self.api_key)

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        return response.choices[0].message.content or ""

    def vision(self, prompt: str, image_paths: list[str], system: str = "") -> str:
        from openai import OpenAI

        client = OpenAI(base_url=self.config.api_base, api_key=self.api_key)

        content = []
        for img_path in image_paths:
            b64 = _image_to_base64(img_path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        content.append({"type": "text", "text": prompt})

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})

        response = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        return response.choices[0].message.content or ""


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API provider."""

    def complete(self, prompt: str, system: str = "") -> str:
        import httpx

        url = f"{self.config.api_base}/models/{self.config.model}:generateContent"
        headers = {"Content-Type": "application/json"}
        params = {"key": self.api_key}

        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": self.config.max_tokens,
                "temperature": self.config.temperature,
            },
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}

        resp = httpx.post(url, json=body, headers=headers, params=params, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def vision(self, prompt: str, image_paths: list[str], system: str = "") -> str:
        import httpx

        url = f"{self.config.api_base}/models/{self.config.model}:generateContent"
        headers = {"Content-Type": "application/json"}
        params = {"key": self.api_key}

        parts = []
        for img_path in image_paths:
            b64 = _image_to_base64(img_path)
            parts.append({
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": b64,
                }
            })
        parts.append({"text": prompt})

        body = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "maxOutputTokens": self.config.max_tokens,
                "temperature": self.config.temperature,
            },
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}

        resp = httpx.post(url, json=body, headers=headers, params=params, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]


# Provider registry
PROVIDERS: dict[str, type[BaseLLMProvider]] = {
    "openrouter": OpenAICompatibleProvider,
    "openai": OpenAICompatibleProvider,
    "local_vllm": OpenAICompatibleProvider,
    "gemini": GeminiProvider,
}


def get_provider(role: str, providers_config: ProvidersConfig) -> BaseLLMProvider:
    """Get the LLM provider for a given role (vision, text, etc.)."""
    provider_name = providers_config.roles.get(role)
    if not provider_name:
        raise ValueError(f"No provider configured for role '{role}'")

    config = providers_config.providers.get(provider_name)
    if not config:
        raise ValueError(f"Provider '{provider_name}' not found in config")

    cls = PROVIDERS.get(provider_name)
    if not cls:
        raise ValueError(f"Unknown provider type: '{provider_name}'")

    return cls(config)


def _image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
