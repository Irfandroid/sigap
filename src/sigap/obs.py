from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

PRICING_USD_PER_MTOK = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gemini-2.5-flash": (0.30, 2.50),
    "claude-sonnet-4-5": (3.00, 15.00),
}


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    rate_in, rate_out = PRICING_USD_PER_MTOK.get(model, (0.0, 0.0))
    return round(tokens_in / 1e6 * rate_in + tokens_out / 1e6 * rate_out, 6)


class Tracer:
    """Append-only JSONL. One line per request, PII already masked by the caller."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        payload = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def metrics(self) -> dict:
        rows = self.records()
        if not rows:
            return {"requests": 0}
        latencies = sorted(r.get("latency_ms", 0) for r in rows)
        handoffs = sum(1 for r in rows if r.get("handoff_id"))
        return {
            "requests": len(rows),
            "latency_ms_p50": latencies[len(latencies) // 2],
            "latency_ms_p95": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))],
            "handoff_rate": round(handoffs / len(rows), 3),
            "avg_confidence": round(sum(r.get("confidence", 0) for r in rows) / len(rows), 3),
            "total_cost_usd": round(sum(r.get("cost_usd", 0) for r in rows), 6),
            "by_intent": {i: sum(1 for r in rows if r.get("intent") == i) for i in sorted({r.get("intent") for r in rows})},
        }
