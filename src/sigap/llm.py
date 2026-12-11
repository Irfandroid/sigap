from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import httpx

from .config import Settings
from .tools import TOOL_SCHEMAS

log = logging.getLogger("sigap.llm")

SYSTEM = """Kamu router untuk agen operasional restoran berbahasa Indonesia.
Pilih intent: cost, stock, sales, quote, knowledge, atau handoff.
Panggil tool yang tersedia untuk mengambil angka. Jangan pernah menghitung sendiri.
Jika permintaan ambigu atau di luar cakupan SOP, pakai intent handoff.
Balas HANYA JSON: {"intent": "...", "tool_calls": [{"name": "...", "args": {...}}]}
"""


@dataclass
class Plan:
    intent: str
    calls: list[dict] = field(default_factory=list)
    source: str = "rules"
    tokens_in: int = 0
    tokens_out: int = 0


def _openai_tools() -> list[dict]:
    return [{"type": "function", "function": s} for s in TOOL_SCHEMAS]


def _gemini_tools() -> list[dict]:
    decls = [
        {
            "name": s["name"],
            "description": s["description"],
            "parameters": s["parameters"],
        }
        for s in TOOL_SCHEMAS
    ]
    return [{"functionDeclarations": decls}]


def parse_json_block(text: str) -> dict | None:
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


class LLMClient:
    """Thin provider adapter. The model routes and picks tools; tools do the math."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = settings.llm_provider
        self.model = settings.model_name()

    @property
    def enabled(self) -> bool:
        return self.provider in {"openai", "gemini", "anthropic"} and bool(self.settings.api_key)

    def plan(self, text: str, note: str = "") -> Plan | None:
        if not self.enabled:
            return None
        try:
            if self.provider == "openai":
                return self._openai(text, note)
            if self.provider == "gemini":
                return self._gemini(text, note)
            if self.provider == "anthropic":
                return self._anthropic(text, note)
        except (httpx.HTTPError, OSError, KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("llm fallback: %s", exc)
        return None

    def _openai(self, text: str, note: str) -> Plan:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{text}\n\nKonteks sesi: {note}"},
            ],
            "tools": _openai_tools(),
            "tool_choice": "auto",
            "temperature": 0,
        }
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.settings.api_key}"},
            json=body,
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        msg = payload["choices"][0]["message"]
        usage = payload.get("usage", {})
        calls = [
            {"name": c["function"]["name"], "args": json.loads(c["function"].get("arguments") or "{}")}
            for c in msg.get("tool_calls") or []
        ]
        intent = "knowledge"
        if calls:
            intent = {"get_recipe_cost": "cost", "check_stock": "stock", "get_sales_summary": "sales", "draft_quote": "quote"}.get(calls[0]["name"], "knowledge")
        return Plan(intent, calls, source="openai", tokens_in=usage.get("prompt_tokens", 0), tokens_out=usage.get("completion_tokens", 0))

    def _gemini(self, text: str, note: str) -> Plan:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": [{"role": "user", "parts": [{"text": f"{text}\n\nKonteks sesi: {note}"}]}],
            "tools": _gemini_tools(),
            "generationConfig": {"temperature": 0},
        }
        resp = httpx.post(url, params={"key": self.settings.api_key}, json=body, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        parts = payload["candidates"][0]["content"]["parts"]
        usage = payload.get("usageMetadata", {})
        calls = [
            {"name": p["functionCall"]["name"], "args": p["functionCall"].get("args", {})}
            for p in parts
            if "functionCall" in p
        ]
        intent = "knowledge"
        for p in parts:
            if "text" in p:
                parsed = parse_json_block(p["text"])
                if parsed and parsed.get("intent"):
                    intent = str(parsed["intent"])
        if calls and intent == "knowledge":
            intent = {"get_recipe_cost": "cost", "check_stock": "stock", "get_sales_summary": "sales", "draft_quote": "quote"}.get(calls[0]["name"], "knowledge")
        return Plan(intent, calls, source="gemini", tokens_in=usage.get("promptTokenCount", 0), tokens_out=usage.get("candidatesTokenCount", 0))

    def _anthropic(self, text: str, note: str) -> Plan:
        body = {
            "model": self.model,
            "max_tokens": 512,
            "system": SYSTEM,
            "messages": [{"role": "user", "content": f"{text}\n\nKonteks sesi: {note}"}],
            "tools": [
                {"name": s["name"], "description": s["description"], "input_schema": s["parameters"]}
                for s in TOOL_SCHEMAS
            ],
            "temperature": 0,
        }
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.settings.api_key, "anthropic-version": "2023-06-01"},
            json=body,
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        blocks = payload["content"]
        usage = payload.get("usage", {})
        calls = [{"name": b["name"], "args": b.get("input", {})} for b in blocks if b.get("type") == "tool_use"]
        intent = "knowledge"
        if calls:
            intent = {"get_recipe_cost": "cost", "check_stock": "stock", "get_sales_summary": "sales", "draft_quote": "quote"}.get(calls[0]["name"], "knowledge")
        for b in blocks:
            if b.get("type") == "text":
                parsed = parse_json_block(b["text"])
                if parsed and parsed.get("intent"):
                    intent = str(parsed["intent"])
        return Plan(intent, calls, source="anthropic", tokens_in=usage.get("input_tokens", 0), tokens_out=usage.get("output_tokens", 0))
