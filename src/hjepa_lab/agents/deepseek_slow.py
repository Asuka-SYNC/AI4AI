"""Minimal async-compatible DeepSeek slow-planner client.

This client is intentionally small.  It talks to the OpenAI-compatible DeepSeek
endpoint using only the standard library, loads credentials from a local .env
file, and asks for one short JSON object.  The key is never logged.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


def load_dotenv(path: str | Path = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


@dataclass
class SlowConfig:
    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com/v1"
    system_prompt: str = "你是机器人慢规划器。只输出一个简短合法的 JSON 对象，不要输出额外解释。"
    temperature: float = 0.0
    max_tokens: int = 96
    response_format: str = "json_object"
    timeout: float = 30.0


class DeepSeekSlow:
    def __init__(self, config: Optional[SlowConfig] = None, env_path: str | Path = ".env"):
        load_dotenv(env_path)
        self.config = config or SlowConfig()
        self.api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = os.environ.get("DEEPSEEK_BASE_URL", self.config.base_url).rstrip("/")
        self.model = os.environ.get("DEEPSEEK_MODEL", self.config.model)
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set; set it in .env or the shell environment.")

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/deepseek_slow.yaml", env_path: str | Path = ".env") -> "DeepSeekSlow":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        cfg = SlowConfig(
            model=raw.get("model", SlowConfig.model),
            base_url=raw.get("base_url", SlowConfig.base_url),
            system_prompt=raw.get("system_prompt", SlowConfig.system_prompt),
            temperature=float(raw.get("temperature", SlowConfig.temperature)),
            max_tokens=int(raw.get("max_tokens", SlowConfig.max_tokens)),
            response_format=raw.get("response_format", SlowConfig.response_format),
            timeout=float(raw.get("timeout", SlowConfig.timeout)),
        )
        return cls(cfg, env_path=env_path)

    def act(self, user_text: str, context: Optional[str] = None) -> str:
        """Return only the assistant's compact JSON text.  Never log the API key."""
        messages = [{"role": "system", "content": self.config.system_prompt}]
        if context:
            messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": user_text})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }
        if self.config.response_format:
            payload["response_format"] = {"type": self.config.response_format}
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail}") from exc
        try:
            return raw["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected DeepSeek response shape: {raw}") from exc
