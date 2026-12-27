# Author: Rajib Dash
"""A small client for language models behind an OpenAI-style chat API.

Many servers offer this interface, both local ones (such as vLLM or
Ollama) and hosted ones. Only the standard library is used. Prompts contain
network data, so the default address is the user's own machine.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model could not be reached or gave an unusable reply."""


class RequestRefusedError(LLMError):
    """The server does not accept this form of request."""


@dataclass
class LLMSettings:
    """Where the model runs and how it should answer."""

    name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    base_url: str = "http://localhost:8000/v1"
    temperature: float = 0.0
    max_tokens: int = 1024
    top_p: float = 1.0
    timeout_seconds: float = 120.0
    #: Name of the environment variable with the API key, if one is needed.
    #: The key itself never belongs in a settings file.
    api_key_env: str = ""


def load_llm_settings(path: str) -> LLMSettings:
    """Read the ``model`` section of a YAML file such as
    ``configs/llm/default.yaml``. Raises ``ValueError`` if it is invalid."""
    import yaml

    with open(path, encoding="utf-8") as handle:
        try:
            data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f"not valid YAML: {exc}") from exc
    values = data.get("model") if isinstance(data, dict) else None
    if not isinstance(values, dict):
        raise ValueError("a 'model' section is required")

    defaults = LLMSettings()
    known = {item.name for item in fields(LLMSettings)}
    if unknown := set(values) - known:
        raise ValueError(f"unknown setting in 'model': {', '.join(sorted(map(str, unknown)))}")
    for name, value in values.items():
        if isinstance(getattr(defaults, name), str):
            valid = isinstance(value, str)
        else:
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
        if not valid:
            raise ValueError(f"'model.{name}' has an invalid value: {value!r}")
    settings = LLMSettings(**values)
    if not settings.base_url.startswith(("http://", "https://")):
        raise ValueError("'model.base_url' must start with http:// or https://")
    if settings.base_url.startswith("http://") and not _is_this_computer(settings.base_url):
        logger.warning("%s is not encrypted, so others may read the data sent to it", settings.base_url)
    return settings


def _is_this_computer(url: str) -> bool:
    """True if data sent to this address never leaves the computer."""
    host = urlsplit(url).hostname or ""
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _ask(settings: LLMSettings, path: str, payload: dict[str, Any]) -> Any:
    """Send one request and return the decoded reply. Raises ``LLMError`` if
    there is none."""
    headers = {"Content-Type": "application/json"}
    if settings.api_key_env:
        key = os.environ.get(settings.api_key_env)
        if not key:
            raise LLMError(f"environment variable {settings.api_key_env} is not set")
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        settings.base_url.rstrip("/") + path, data=json.dumps(payload).encode("utf-8"), headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.timeout_seconds) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        kind = RequestRefusedError if exc.code in (400, 422) else LLMError
        raise kind(f"no usable reply from {settings.base_url}: {exc}") from exc
    # OSError covers refused connections and timeouts.
    except (OSError, ValueError) as exc:
        raise LLMError(f"no usable reply from {settings.base_url}: {exc}") from exc


class ChatClient:
    """Sends one question to the model and returns its answer as text."""

    def __init__(self, settings: LLMSettings | None = None) -> None:
        """Create a client. No connection is made until ``complete`` is called."""
        self.settings = settings or LLMSettings()
        #: Extra setting that makes the model reply with JSON. Not every
        #: server knows it, so it is dropped if the server refuses it.
        self._format: dict[str, Any] = {"response_format": {"type": "json_object"}}

    def complete(self, system: str, user: str) -> str:
        """Return the model's reply. Raises ``LLMError`` if there is none."""
        settings = self.settings
        request = {
            "model": settings.name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "top_p": settings.top_p,
        }
        try:
            reply = _ask(settings, "/chat/completions", {**request, **self._format})
        except RequestRefusedError:
            if not self._format:
                raise
            reply = _ask(settings, "/chat/completions", request)
            self._format = {}
        try:
            content = reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"no usable reply from {settings.base_url}: {exc!r}") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError("the model returned an empty reply")
        return content


class EmbeddingClient:
    """Turns texts into vectors that show how similar their meanings are."""

    def __init__(self, settings: LLMSettings) -> None:
        """Create a client. No connection is made until ``embed`` is called."""
        self.settings = settings

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector for each text. Raises ``LLMError`` on failure."""
        settings = self.settings
        reply = _ask(settings, "/embeddings", {"model": settings.name, "input": list(texts)})
        try:
            items = sorted(reply["data"], key=lambda item: item["index"])
            return [[float(value) for value in item["embedding"]] for item in items]
        except (KeyError, TypeError, ValueError) as exc:
            raise LLMError(f"no usable reply from {settings.base_url}: {exc!r}") from exc
