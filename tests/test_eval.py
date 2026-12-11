from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_golden_set_holds_the_quality_bar():
    runner = _load_runner()
    import json

    data = [json.loads(line) for line in (ROOT / "eval" / "golden.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    _, metrics = runner.run(data)
    assert metrics["intent_accuracy"] >= 0.9
    assert metrics["tool_accuracy"] >= 0.9
    assert metrics["fact_coverage"] >= 0.85
    assert metrics["handoff_recall"] >= 0.8
    assert metrics["handoff_precision"] >= 0.9
