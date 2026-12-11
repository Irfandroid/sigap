from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    db_path: Path = field(default_factory=lambda: Path(os.getenv("SIGAP_DB", ARTIFACT_DIR / "sigap.db")))
    traces_path: Path = field(default_factory=lambda: Path(os.getenv("SIGAP_TRACES", ARTIFACT_DIR / "traces.jsonl")))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("SIGAP_DATA", DATA_DIR)))
    llm_provider: str = field(default_factory=lambda: os.getenv("SIGAP_LLM", "offline").lower())
    llm_model: str = field(default_factory=lambda: os.getenv("SIGAP_MODEL", ""))
    api_key: str = field(default_factory=lambda: os.getenv("SIGAP_API_KEY", ""))
    embed_provider: str = field(default_factory=lambda: os.getenv("SIGAP_EMBED", "off").lower())
    confidence_threshold: float = field(default_factory=lambda: _float("SIGAP_CONFIDENCE", 0.55))
    session_turns: int = field(default_factory=lambda: int(os.getenv("SIGAP_SESSION_TURNS", "6")))

    def model_name(self) -> str:
        if self.llm_model:
            return self.llm_model
        return {
            "gemini": "gemini-2.5-flash",
            "openai": "gpt-4.1-mini",
            "anthropic": "claude-sonnet-4-5",
        }.get(self.llm_provider, "offline")
