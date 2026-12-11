"""Measure the voice path: raw WER and post-correction task accuracy.

    SIGAP_AUDIO=1 python eval/voice_eval.py

Needs `faster-whisper` and the four fixtures in samples/ (see scripts/make_voice_samples.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigap.agent import Agent  # noqa: E402
from sigap.config import Settings  # noqa: E402
from sigap.voice import fix_domain_terms, normalize, transcribe  # noqa: E402

CASES = [
    ("01-stok.mp3", "euh tolong cek stok ayam fillet", "stock", "18 kg"),
    ("02-hpp.mp3", "kalau yang tadi berapa hpp nasi goreng", "cost", "Rp8.300"),
    ("03-penawaran.mp3", "buat penawaran catering dua ratus pax paket premium", "quote", "Rp13.275.600"),
    ("04-refund.mp3", "refund tujuh ratus lima puluh ribu boleh langsung kasir proses", "knowledge", "persetujuan manager"),
]


def wer(ref: str, hyp: str) -> float:
    import re

    r = re.findall(r"[a-z0-9]+", ref.lower())
    h = re.findall(r"[a-z0-9]+", hyp.lower())
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1] / max(len(r), 1)


def main() -> int:
    settings = Settings(llm_provider="offline")
    agent = Agent(settings)
    hotwords = "HPP, pax, penawaran catering, refund, stok, " + ", ".join(
        r["name"] for r in agent.conn.execute("SELECT name FROM menu_item UNION SELECT name FROM ingredient")
    )
    rows = []
    for name, spoken, intent, fact in CASES:
        path = ROOT / "samples" / name
        tr = transcribe(str(path), hotwords=hotwords)
        fixed = fix_domain_terms(tr.text, agent.lexicon)
        result = agent.ask("", staff_id=f"voice-eval-{name}", audio_path=str(path))
        rows.append(
            {
                "file": name,
                "reference": spoken,
                "asr": tr.text,
                "corrected": fixed,
                "wer": round(wer(spoken, tr.text), 3),
                "wer_corrected": round(wer(normalize(spoken), normalize(fixed)), 3),
                "intent": result.intent,
                "intent_ok": result.intent == intent,
                "fact_ok": fact in result.answer,
                "confidence": result.confidence,
            }
        )

    metrics = {
        "fixtures": len(rows),
        "wer_raw_mean": round(sum(r["wer"] for r in rows) / len(rows), 3),
        "wer_corrected_mean": round(sum(r["wer_corrected"] for r in rows) / len(rows), 3),
        "intent_accuracy": round(sum(r["intent_ok"] for r in rows) / len(rows), 3),
        "task_fact_accuracy": round(sum(r["fact_ok"] for r in rows) / len(rows), 3),
    }
    lines = [
        "# Voice evaluation",
        "",
        "Model: faster-whisper `base`, int8, CPU, language id, domain hotwords.",
        "Raw WER compares ASR to the spoken sentence. Corrected WER compares the cleaned transcript",
        "to the canonical form (numbers as digits, fillers dropped) — that is what the agent consumes.",
        "",
        "| Fixture | Raw WER | Corrected WER | Intent | Fact OK | ASR | Corrected |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['file']} | {r['wer'] * 100:.0f}% | {r['wer_corrected'] * 100:.0f}% | {r['intent']} | "
            f"{'yes' if r['fact_ok'] else 'no'} | {r['asr']} | {r['corrected']} |"
        )
    lines += [
        "",
        f"Mean raw WER {metrics['wer_raw_mean'] * 100:.1f}%, corrected WER {metrics['wer_corrected_mean'] * 100:.1f}%, "
        f"intent {metrics['intent_accuracy'] * 100:.0f}%, task facts {metrics['task_fact_accuracy'] * 100:.0f}%.",
        "",
        "Caveat: four short synthetic fixtures, one speaker, no background noise. This measures the",
        "pipeline, not production ASR quality.",
    ]
    (ROOT / "eval" / "voice-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
