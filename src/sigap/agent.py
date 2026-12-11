from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import retrieval, tools
from .config import Settings
from .db import connect, init_db, seed
from .llm import LLMClient, Plan
from .obs import Tracer, cost_usd
from .pii import mask
from .util import norm, pct, qty
from .voice import extract_pax, fix_domain_terms, normalize, transcribe

INTENT_WORDS = {
    "quote": {"penawaran", "quote", "catering", "pax", "tamu", "undangan", "acara", "paket"},
    "cost": {"hpp", "cost", "modal", "biaya", "margin", "untung", "laba"},
    "stock": {"stok", "stock", "sisa", "habis", "reorder", "restock", "menipis", "kritis", "kilo", "kg", "liter"},
    "sales": {"omzet", "penjualan", "terlaris", "laku", "revenue", "omset"},
}
KNOWLEDGE_WORDS = {
    "refund", "sop", "prosedur", "kebijakan", "alergen", "halal", "shift", "kas", "offline",
    "aturan", "pembatalan", "batal", "void", "chiller", "freezer", "alergi", "bon", "selisih",
}
STRONG_KNOWLEDGE = {"refund", "sop", "prosedur", "kebijakan", "alergen", "alergi", "halal", "chiller", "offline", "void", "pembatalan", "batal", "dibatalkan", "shift", "kas"}

DEPT_HINTS = [
    ("finance", {"refund", "pembatalan", "batal", "dibatalkan", "dp"}),
    ("kitchen", {"alergen", "alergi", "halal", "chiller", "freezer", "suhu"}),
    ("sales", {"catering", "penawaran", "paket", "diskon"}),
    ("ops", {"shift", "kas", "pos", "offline", "void", "bon"}),
]


def _dept_for(text: str) -> str | None:
    tokens = set(norm(text).split())
    for dept, words in DEPT_HINTS:
        if tokens & words:
            return dept
    return None
REFERENTS = {"tadi", "itu", "tersebut", "sebelumnya", "barusan"}


@dataclass
class Citation:
    title: str
    chunk_id: str


@dataclass
class AskResult:
    trace_id: str
    answer: str
    intent: str
    confidence: float
    citations: list[Citation] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)
    handoff_id: str | None = None
    latency_ms: int = 0
    source: str = "rules"
    needs_clarification: bool = False

    def as_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "answer": self.answer,
            "intent": self.intent,
            "confidence": self.confidence,
            "citations": [c.__dict__ for c in self.citations],
            "tools": self.tool_results,
            "handoff_id": self.handoff_id,
            "latency_ms": self.latency_ms,
            "source": self.source,
            "needs_clarification": self.needs_clarification,
        }


def _find_name(conn: sqlite3.Connection, table: str, text: str, resolver) -> sqlite3.Row | None:
    best, best_len = None, 0
    for row in conn.execute(f"SELECT * FROM {table}"):
        tokens = [t for t in norm(row["name"]).split() if len(t) > 2]
        if tokens and all(t in norm(text) for t in tokens) and len(tokens) > best_len:
            best, best_len = row, len(tokens)
    return best or resolver(conn, text)


def _detect_intent(text: str) -> str | None:
    tokens = set(norm(text).split())
    if tokens & STRONG_KNOWLEDGE:
        return "knowledge"
    scores = {intent: len(tokens & words) for intent, words in INTENT_WORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else None


def _parse_days(text: str) -> int:
    m = re.search(r"(\d{1,3})\s*hari", text, re.IGNORECASE)
    if m:
        return max(1, min(90, int(m.group(1))))
    if re.search(r"\bhari ini\b", text, re.IGNORECASE):
        return 1
    if re.search(r"\b(minggu ini|7 hari|seminggu)\b", text, re.IGNORECASE):
        return 7
    if re.search(r"\b(bulan ini|30 hari)\b", text, re.IGNORECASE):
        return 30
    return 7


def _parse_package(text: str) -> str:
    for key in ("executive", "premium", "hemat"):
        if key in norm(text):
            return key
    return "hemat"


GENERIC = {
    "hpp", "cost", "modal", "margin", "biaya", "untung", "laba", "berapa", "stok", "sisa", "cek",
    "nya", "yang", "itu", "ini", "dong", "ya", "untuk", "di", "dan", "menu", "bahan", "punya",
}


def _content_tokens(text: str) -> list[str]:
    return [t for t in norm(text).split() if t not in GENERIC and len(t) > 1]


class RulePlanner:
    """Deterministic planner used offline, in tests, and as LLM fallback."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def plan(self, text: str, session: dict) -> Plan:
        intent = _detect_intent(text)
        ctx_text = text
        if intent is None and KNOWLEDGE_WORDS & set(norm(text).split()):
            intent = "knowledge"
        if intent is None:
            intent = "knowledge"

        if intent == "cost":
            menu = _find_name(self.conn, "menu_item", ctx_text, tools.resolve_menu)
            if menu is None and REFERENTS & set(norm(text).split()) and session.get("last_menu"):
                menu = tools.resolve_menu(self.conn, session["last_menu"])
            if menu is None:
                leftover = _content_tokens(text)
                if leftover:
                    return Plan("cost", [{"name": "get_recipe_cost", "args": {"menu": " ".join(leftover)}}], source="rules")
                return Plan("cost", [], source="rules")
            return Plan("cost", [{"name": "get_recipe_cost", "args": {"menu": menu["name"]}}], source="rules")

        if intent == "stock":
            ing = _find_name(self.conn, "ingredient", ctx_text, tools.resolve_ingredient)
            if ing is None and REFERENTS & set(norm(text).split()) and session.get("last_ingredient"):
                ing = tools.resolve_ingredient(self.conn, session["last_ingredient"])
            if ing is None:
                return Plan("stock", [{"name": "list_low_stock", "args": {}}], source="rules")
            return Plan("stock", [{"name": "check_stock", "args": {"ingredient": ing["name"]}}], source="rules")

        if intent == "sales":
            return Plan("sales", [{"name": "get_sales_summary", "args": {"days": _parse_days(text)}}], source="rules")

        if intent == "quote":
            pax = extract_pax(text) or session.get("last_pax")
            if not pax:
                return Plan("quote", [], source="rules")
            event = ""
            m = re.search(r"(pernikahan|nikahan|kantor|ulang tahun|arisan|seminar|wisuda|syukuran)", text, re.IGNORECASE)
            if m:
                event = m.group(1).lower()
            return Plan(
                "quote",
                [{"name": "draft_quote", "args": {"pax": int(pax), "package": _parse_package(text), "event": event}}],
                source="rules",
            )

        return Plan("knowledge", [{"name": "search_knowledge", "args": {"query": text, "dept": _dept_for(text)}}], source="rules")


class Agent:
    def __init__(self, settings: Settings | None = None, conn: sqlite3.Connection | None = None, embedder=None):
        self.settings = settings or Settings()
        self.conn = conn or connect(self.settings.db_path)
        init_db(self.conn)
        seed(self.conn, self.settings.data_dir)
        self.kb = retrieval.load(self.conn, embedder)
        self.llm = LLMClient(self.settings)
        self.tracer = Tracer(self.settings.traces_path)
        self.rules = RulePlanner(self.conn)
        self.lexicon = self._lexicon()

    def _lexicon(self) -> set[str]:
        names = [r["name"] for r in self.conn.execute("SELECT name FROM menu_item UNION SELECT name FROM ingredient")]
        words = {w for n in names for w in norm(n).split() if len(w) > 2}
        words |= {
            "refund", "hpp", "pax", "penawaran", "catering", "stok", "diskon", "ppn", "void",
            "shift", "kasir", "manager", "chiller", "alergen", "bon", "sop", "mengandung",
        }
        return words

    # -- session ---------------------------------------------------------
    def load_session(self, staff_id: str, outlet_id: str) -> dict:
        row = self.conn.execute("SELECT state FROM session WHERE staff_id = ? AND outlet_id = ?", (staff_id, outlet_id)).fetchone()
        return json.loads(row["state"]) if row else {}

    def save_session(self, staff_id: str, outlet_id: str, state: dict) -> None:
        self.conn.execute(
            """INSERT INTO session (staff_id, outlet_id, state, updated_at) VALUES (?,?,?,?)
               ON CONFLICT(staff_id, outlet_id) DO UPDATE SET state = excluded.state, updated_at = excluded.updated_at""",
            (staff_id, outlet_id, json.dumps(state, ensure_ascii=False), datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        self.conn.commit()

    # -- handoff ---------------------------------------------------------
    def open_handoff(self, staff_id: str, outlet_id: str, reason: str, summary: str) -> str:
        hid = "HND-" + uuid.uuid4().hex[:6].upper()
        self.conn.execute(
            "INSERT INTO handoff (id, staff_id, outlet_id, reason, summary, created_at) VALUES (?,?,?,?,?,?)",
            (hid, staff_id, outlet_id, reason, mask(summary)[:500], datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        self.conn.commit()
        return hid

    def handoffs(self, status: str = "open") -> list[dict]:
        rows = self.conn.execute("SELECT * FROM handoff WHERE status = ? ORDER BY created_at DESC", (status,)).fetchall()
        return [dict(r) for r in rows]

    # -- main ------------------------------------------------------------
    def ask(self, text: str, staff_id: str = "staff-01", outlet_id: str = "kemang", audio_path: str | None = None) -> AskResult:
        started = time.perf_counter()
        trace_id = "TRC-" + uuid.uuid4().hex[:8]
        transcript = ""
        if audio_path:
            hotwords = "HPP, pax, penawaran catering, refund, stok, " + ", ".join(
                r["name"]
                for r in self.conn.execute("SELECT name FROM menu_item UNION SELECT name FROM ingredient")
            )
            tr = transcribe(audio_path, hotwords=hotwords)
            text = fix_domain_terms(tr.text, self.lexicon)
            transcript = text
        text = normalize(text)
        session = self.load_session(staff_id, outlet_id)
        plan = self.llm.plan(text, note=json.dumps({k: v for k, v in session.items() if k != "turns"}, ensure_ascii=False)) or self.rules.plan(text, session)
        plan = self._validate(plan)

        ctx = tools.Context(self.conn, self.kb, outlet_id, staff_id)
        results: list[tools.ToolResult] = []
        for call in plan.calls[:4]:
            results.append(tools.run(call["name"], call.get("args", {}), ctx))

        answer, citations, confidence, clarify = self._compose(plan, results, text, session)
        handoff_id = None
        if confidence < self.settings.confidence_threshold and not clarify:
            dept = {"cost": "kitchen", "stock": "kitchen", "quote": "sales", "sales": "finance"}.get(plan.intent, "ops")
            handoff_id = self.open_handoff(staff_id, outlet_id, f"low_confidence:{plan.intent}", text)
            answer = (
                f"Saya belum cukup yakin untuk menjawab ini sendiri (confidence {pct(confidence * 100, 0)}). "
                f"Saya buat tiket {handoff_id} untuk tim {dept}; ringkasan pertanyaan sudah diteruskan.\n\n{answer}"
            ).strip()

        self._remember(staff_id, outlet_id, session, text, plan, results)
        latency_ms = round((time.perf_counter() - started) * 1000)
        tokens_in, tokens_out = plan.tokens_in, plan.tokens_out
        cost = cost_usd(self.settings.model_name(), tokens_in, tokens_out)

        self.tracer.write(
            {
                "trace_id": trace_id,
                "staff_id": staff_id,
                "outlet_id": outlet_id,
                "text_masked": mask(text),
                "intent": plan.intent,
                "tools": [r.name for r in results],
                "tool_ok": [r.ok for r in results],
                "confidence": round(confidence, 3),
                "handoff_id": handoff_id,
                "needs_clarification": clarify,
                "latency_ms": latency_ms,
                "source": plan.source,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost,
            }
        )
        return AskResult(
            trace_id=trace_id,
            answer=answer,
            intent=plan.intent,
            confidence=round(confidence, 3),
            citations=[Citation(c, "") for c in dict.fromkeys(citations)],
            tool_results=[
                {"name": r.name, "ok": r.ok, "data": r.data} for r in results
            ],
            handoff_id=handoff_id,
            latency_ms=latency_ms,
            source=plan.source,
            needs_clarification=clarify,
        )

    # -- helpers ---------------------------------------------------------
    def _validate(self, plan: Plan) -> Plan:
        valid = {s["name"] for s in tools.TOOL_SCHEMAS}
        calls = [c for c in plan.calls if c.get("name") in valid and isinstance(c.get("args", {}), dict)]
        if plan.intent == "handoff":
            return Plan("handoff", [], plan.source)
        return Plan(plan.intent if plan.intent else "knowledge", calls, plan.source)

    def _compose(self, plan: Plan, results: list[tools.ToolResult], text: str, session: dict) -> tuple[str, list[str], float, bool]:
        confidence = 0.92
        citations: list[str] = []
        clarify = False

        if plan.intent == "handoff":
            return (
                "Permintaan ini di luar cakupan data yang bisa saya akses. Saya teruskan ke tim terkait.",
                [],
                0.2,
                False,
            )

        if not results:
            if plan.intent == "quote":
                return (
                    "Berapa jumlah pax dan paket catering yang dipakai (Hemat, Premium, atau Executive)? "
                    "Setelah itu saya bisa hitung total, diskon, PPN, dan DP.",
                    [],
                    0.45,
                    True,
                )
            if plan.intent in {"cost", "stock"}:
                what = "menu" if plan.intent == "cost" else "bahan"
                return f"Menu atau bahan mana yang dimaksud? Sebutkan nama {what} persis seperti di daftar.", [], 0.4, True
            return "Saya belum menangkap pertanyaannya. Bisa diulang dengan nama menu, bahan, atau SOP yang dimaksud?", [], 0.3, False

        parts: list[str] = []
        for res in results:
            if res.ok:
                if res.name == "search_knowledge":
                    passages = res.data["passages"]
                    top = passages[0]
                    # SOPs are short; the whole section is the grounding unit. Cutting it to
                    # the best-matching paragraph can drop the clause that governs the answer.
                    body = self._summarize(top["text"], 1200)
                    parts.append(f"{body}\n\nSumber: [{top['title']}]")
                    citations.extend(res.citations)
                    if top["coverage"] < 0.5:
                        confidence -= 0.15
                    if len(passages) > 1 and passages[1]["title"] != top["title"]:
                        citations.append(passages[1]["title"])
                else:
                    parts.append(res.message)
            else:
                parts.append(res.message)
                confidence -= 0.15

        # Grounding gate: keywords alone are not evidence. Low query coverage means the SOP
        # probably does not answer the question, so it goes to a human instead of guessing.
        if plan.intent == "knowledge":
            coverage = results[0].data.get("coverage", 0)
            unknown = results[0].data.get("unknown", 0)
            if unknown >= 0.45:
                confidence = min(confidence, 0.26)
            elif coverage < 0.2:
                confidence = min(confidence, 0.5)
        if plan.intent == "knowledge" and not citations:
            confidence = min(confidence, 0.35)
        if any(not r.ok for r in results) and plan.intent == "cost":
            confidence = min(confidence, 0.5)

        return "\n\n".join(parts), citations, max(0.05, min(confidence, 0.98)), clarify

    @staticmethod
    def _summarize(text: str, max_chars: int = 600) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) <= max_chars:
            return text
        cut = text[:max_chars].rsplit(". ", 1)[0]
        return cut + "."

    def _remember(self, staff_id: str, outlet_id: str, session: dict, text: str, plan: Plan, results: list[tools.ToolResult]) -> None:
        for res in results:
            if res.name == "get_recipe_cost" and res.ok:
                session["last_menu"] = res.data.get("menu")
            if res.name == "check_stock" and res.ok:
                session["last_ingredient"] = res.data.get("ingredient")
            if res.name == "draft_quote" and res.ok:
                session["last_pax"] = res.data.get("pax")
        session["last_intent"] = plan.intent
        turns = session.get("turns", [])
        turns.append({"text": mask(text)[:200], "intent": plan.intent})
        session["turns"] = turns[-self.settings.session_turns :]
        self.save_session(staff_id, outlet_id, session)
