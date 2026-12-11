from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"

pytestmark = pytest.mark.skipif(
    os.getenv("SIGAP_AUDIO") != "1",
    reason="audio eval downloads a Whisper model; set SIGAP_AUDIO=1 to run it",
)


@pytest.mark.parametrize(
    "name,intent,fact",
    [
        ("01-stok.mp3", "stock", "18 kg"),
        ("02-hpp.mp3", "cost", "Rp8.300"),
        ("03-penawaran.mp3", "quote", "Rp13.275.600"),
        ("04-refund.mp3", "knowledge", "persetujuan manager"),
    ],
)
def test_voice_fixture_end_to_end(agent, name, intent, fact):
    pytest.importorskip("faster_whisper")
    result = agent.ask("", staff_id=f"audio-{name}", audio_path=str(SAMPLES / name))
    assert result.intent == intent
    assert fact in result.answer
