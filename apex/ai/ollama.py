"""Ollama client — local inference with structured output + benchmarking.

Talks to the Ollama HTTP API (default http://localhost:11434). If Ollama is
down or the model is missing, callers get ``ok=False`` and fall back to
deterministic logic — the system must work without a GPU.
"""

from __future__ import annotations

import json
import time
from typing import Any, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from apex.config import SETTINGS
from apex.logging import get_logger

log = get_logger("apex.ai.ollama")

T = TypeVar("T", bound=BaseModel)


class OllamaClient:
    def __init__(self, base_url: str | None = None, timeout: float = 300.0):
        self.base_url = (base_url or SETTINGS.ollama_url).rstrip("/")
        self.timeout = timeout
        self._available: bool | None = None
        self._avail_ts: float = 0.0
        self._models_cache: list[str] | None = None
        self._models_ts: float = 0.0

    # -- health --------------------------------------------------------------

    def available(self) -> bool:
        now = time.time()
        if self._available is not None and (now - self._avail_ts) < 60.0:
            return self._available
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            self._available = r.status_code == 200
            if self._available:
                self._models_cache = [
                    m["name"] for m in r.json().get("models", [])
                ]
                self._models_ts = now
        except Exception:  # noqa: BLE001
            self._available = False
        self._avail_ts = now
        return self._available

    def models(self) -> list[str]:
        now = time.time()
        if self._models_cache is not None and (now - self._models_ts) < 60.0:
            return self._models_cache
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=10)
            r.raise_for_status()
            self._models_cache = [m["name"] for m in r.json().get("models", [])]
            self._models_ts = now
            return self._models_cache
        except Exception:  # noqa: BLE001
            return []

    def has_model(self, name: str) -> bool:
        """True if ``name`` (or exact tag match) is installed in Ollama."""
        installed = self.models()
        if not installed:
            return False
        if name in installed:
            return True
        if ":" not in name:
            return any(m.split(":")[0] == name for m in installed)
        return False

    def ensure_model(self, name: str) -> bool:
        """Pull the model if missing (best-effort, can be slow)."""
        have = self.models()
        if any(name.split(":")[0] in m for m in have):
            return True
        try:
            log.info("ollama_pulling_model", model=name)
            r = requests.post(
                f"{self.base_url}/api/pull", json={"name": name, "stream": False},
                timeout=3600,
            )
            return r.status_code == 200
        except Exception as exc:  # noqa: BLE001
            log.warning("ollama_pull_failed", model=name, error=str(exc))
            return False

    # -- inference -------------------------------------------------------------

    def generate(
        self,
        model: str,
        prompt: str,
        schema: type[T] | None = None,
        system: str | None = None,
        temperature: float = 0.1,
        num_predict: int = 800,
    ) -> tuple[T | dict | str | None, dict[str, Any]]:
        """One-shot generation. Returns (parsed, meta).

        With ``schema`` the response is constrained to JSON and validated;
        invalid output is retried once with a stricter prompt.
        """
        meta: dict[str, Any] = {"model": model, "ok": False}
        if not self.available():
            meta["error"] = "ollama unavailable"
            return None, meta
        if not self.has_model(model):
            meta["error"] = f"model {model} not installed"
            return None, meta

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            # Keep the model resident between calls — reloads cost minutes
            # on CPU-only hardware.
            "keep_alive": "30m",
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
        if system:
            payload["system"] = system
        if schema is not None:
            payload["format"] = schema.model_json_schema()

        t0 = time.time()
        try:
            r = requests.post(
                f"{self.base_url}/api/generate", json=payload,
                timeout=self.timeout,
            )
            r.raise_for_status()
            body = r.json()
        except Exception as exc:  # noqa: BLE001
            meta["error"] = str(exc)
            return None, meta
        meta["elapsed_s"] = round(time.time() - t0, 2)
        meta["eval_count"] = body.get("eval_count")
        meta["eval_duration_s"] = round(
            (body.get("eval_duration") or 0) / 1e9, 2
        )

        text = (body.get("response") or "").strip()
        if schema is None:
            meta["ok"] = True
            return text, meta

        for attempt in (1, 2):
            try:
                data = json.loads(text)
                parsed = schema.model_validate(data)
                meta["ok"] = True
                meta["attempts"] = attempt
                return parsed, meta
            except (json.JSONDecodeError, ValidationError) as exc:
                meta["last_error"] = str(exc)[:300]
                # One repair attempt with explicit instruction.
                prompt = (
                    "Return ONLY a single valid JSON object matching this "
                    f"schema, no prose. Schema: {schema.model_json_schema()}\n\n"
                    f"Previous invalid output:\n{text[:2000]}"
                )
                payload["prompt"] = prompt
                try:
                    r = requests.post(
                        f"{self.base_url}/api/generate", json=payload,
                        timeout=self.timeout,
                    )
                    r.raise_for_status()
                    text = (r.json().get("response") or "").strip()
                except Exception as exc2:  # noqa: BLE001
                    meta["error"] = str(exc2)
                    return None, meta
        return None, meta


CLIENT = OllamaClient()


def benchmark(models: list[str] | None = None, prompt: str | None = None) -> list[dict]:
    """Quick CPU benchmark: tokens/sec + latency per model."""
    models = models or [SETTINGS.ollama_model_small, SETTINGS.ollama_model_large]
    prompt = prompt or (
        "Classify this headline for a stock-market news pipeline. Reply with "
        "JSON: {\"is_financial_news\": bool, \"event_type\": str, "
        "\"materiality\": 0-1}.\n\n"
        "Headline: 'Reliance Industries wins ₹12,000 crore order from Indian "
        "Railways for advanced telecom systems.'"
    )
    results = []
    for m in models:
        CLIENT.ensure_model(m)
        out, meta = CLIENT.generate(m, prompt, num_predict=256)
        tok_s = None
        if meta.get("eval_count") and meta.get("eval_duration_s"):
            tok_s = round(meta["eval_count"] / max(meta["eval_duration_s"], 1e-6), 1)
        results.append(
            {
                "model": m,
                "ok": meta.get("ok"),
                "elapsed_s": meta.get("elapsed_s"),
                "tokens_per_s": tok_s,
                "eval_count": meta.get("eval_count"),
                "error": meta.get("error"),
            }
        )
    return results
