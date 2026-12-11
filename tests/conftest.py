from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigap.agent import Agent  # noqa: E402
from sigap.config import Settings  # noqa: E402


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(db_path=tmp_path / "sigap.db", traces_path=tmp_path / "traces.jsonl", llm_provider="offline")


@pytest.fixture()
def agent(settings: Settings) -> Agent:
    return Agent(settings)
