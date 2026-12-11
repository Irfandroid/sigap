from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigap.agent import Agent  # noqa: E402
from sigap.config import Settings  # noqa: E402

HERE = Path(__file__).resolve().parent


def run(cases: list[dict]) -> tuple[list[dict], dict]:
    db = ROOT / "artifacts" / "eval.db"
    traces = ROOT / "artifacts" / "eval-traces.jsonl"
    for p in (db, traces):
        p.unlink(missing_ok=True)
    settings = Settings(db_path=db, traces_path=traces, llm_provider="offline")
    agent = Agent(settings)

    rows = []
    for case in cases:
        result = agent.ask(
            case["text"],
            staff_id=f"eval-{case['id']}",
            outlet_id=case.get("outlet", "kemang"),
        )
        answer_lower = result.answer.lower()
        must_hits = [m for m in case.get("must", []) if m.lower() in answer_lower]
        predicted_handoff = result.handoff_id is not None
        expected = case["expect"]
        rows.append(
            {
                "id": case["id"],
                "text": case["text"],
                "intent_ok": result.intent == case["intent"],
                "intent": result.intent,
                "tools_ok": set(t["name"] for t in result.tool_results) == set(case["tools"]) if expected == "answer" else None,
                "tools": [t["name"] for t in result.tool_results],
                "fact_ok": len(must_hits) == len(case.get("must", [])),
                "must_hits": must_hits,
                "expect": expected,
                "handoff": predicted_handoff,
                "clarify_ok": result.needs_clarification == (expected == "clarify"),
                "confidence": result.confidence,
                "latency_ms": result.latency_ms,
                "answer": result.answer,
            }
        )

    answered = [r for r in rows if r["expect"] == "answer"]
    tp = sum(1 for r in rows if r["expect"] == "handoff" and r["handoff"])
    fp = sum(1 for r in rows if r["expect"] != "handoff" and r["handoff"])
    fn = sum(1 for r in rows if r["expect"] == "handoff" and not r["handoff"])
    lat = [r["latency_ms"] for r in rows]
    by_intent: dict[str, list[bool]] = {}
    for r in rows:
        by_intent.setdefault(r["intent"], []).append(r["intent_ok"])

    metrics = {
        "cases": len(rows),
        "intent_accuracy": round(sum(r["intent_ok"] for r in rows) / len(rows), 3),
        "tool_accuracy": round(sum(r["tools_ok"] for r in answered) / len(answered), 3),
        "fact_coverage": round(sum(r["fact_ok"] for r in answered) / len(answered), 3),
        "handoff_precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
        "handoff_recall": round(tp / (tp + fn), 3) if tp + fn else 1.0,
        "clarify_accuracy": round(
            sum(1 for r in rows if r["expect"] == "clarify" and r["clarify_ok"])
            / max(1, sum(1 for r in rows if r["expect"] == "clarify")),
            3,
        ),
        "latency_ms_p50": statistics.median(lat),
        "latency_ms_p95": sorted(lat)[min(len(lat) - 1, int(len(lat) * 0.95))],
        "avg_confidence": round(statistics.mean(r["confidence"] for r in rows), 3),
        "by_intent": {k: round(sum(v) / len(v), 3) for k, v in by_intent.items()},
    }
    return rows, metrics


def report(rows: list[dict], metrics: dict) -> str:
    failures = [
        r
        for r in rows
        if not (
            r["intent_ok"]
            and r["fact_ok"]
            and (r["tools_ok"] in (True, None))
            and (r["expect"] == "handoff" or not r["handoff"])
            and (r["expect"] != "handoff" or r["handoff"])
            and (r["expect"] != "clarify" or r["clarify_ok"])
        )
    ]
    lines = [
        "# Evaluation report",
        "",
        f"Cases: {metrics['cases']} · planner: rules (offline) · provider: offline",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Intent accuracy | {metrics['intent_accuracy'] * 100:.1f}% |",
        f"| Tool-call accuracy | {metrics['tool_accuracy'] * 100:.1f}% |",
        f"| Required-fact coverage | {metrics['fact_coverage'] * 100:.1f}% |",
        f"| Handoff precision | {metrics['handoff_precision'] * 100:.1f}% |",
        f"| Handoff recall | {metrics['handoff_recall'] * 100:.1f}% |",
        f"| Clarification accuracy | {metrics['clarify_accuracy'] * 100:.1f}% |",
        f"| Latency p50 / p95 | {metrics['latency_ms_p50']:.0f} ms / {metrics['latency_ms_p95']:.0f} ms |",
        f"| Average confidence | {metrics['avg_confidence']:.2f} |",
        "",
        "## Intent accuracy by predicted intent",
        "",
        "| Intent | Accuracy |",
        "| --- | --- |",
    ]
    for intent, acc in metrics["by_intent"].items():
        lines.append(f"| {intent} | {acc * 100:.0f}% |")
    lines.append("")
    lines.append(f"## Failures ({len(failures)})")
    lines.append("")
    if not failures:
        lines.append("None.")
    for r in failures:
        lines.append(f"### {r['id']} — {r['text']}")
        lines.append(f"- intent: expected `{r['expect']}`, got `{r['intent']}` (tools: {', '.join(r['tools']) or '-'})")
        lines.append(f"- facts hit: {r['must_hits'] or 'none'}; handoff: {r['handoff']}; confidence: {r['confidence']}")
        lines.append(f"- answer: {r['answer'].splitlines()[0][:300]}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="golden", choices=["golden", "heldout"])
    parser.add_argument("--check", action="store_true", help="Exit non-zero below thresholds")
    args = parser.parse_args()
    cases = [json.loads(line) for line in (HERE / f"{args.set}.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    rows, metrics = run(cases)
    report_name = "report.md" if args.set == "golden" else f"report-{args.set}.md"
    latest_name = "latest.json" if args.set == "golden" else f"latest-{args.set}.json"
    (HERE / latest_name).write_text(json.dumps({"metrics": metrics, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    (HERE / report_name).write_text(report(rows, metrics), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.check:
        thresholds = {"intent_accuracy": 0.9, "tool_accuracy": 0.9, "fact_coverage": 0.85, "handoff_recall": 0.8, "handoff_precision": 0.9}
        failed = {k: (metrics[k], v) for k, v in thresholds.items() if metrics[k] < v}
        if failed:
            print("THRESHOLD FAIL:", failed, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
