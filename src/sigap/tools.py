from __future__ import annotations

import difflib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta

from .retrieval import KnowledgeBase
from .util import norm, pct, qty, rupiah

PACKAGES = {
    "hemat": {"label": "Paket Hemat", "price": 45_000, "min_pax": 50},
    "premium": {"label": "Paket Premium", "price": 65_000, "min_pax": 50},
    "executive": {"label": "Paket Executive", "price": 85_000, "min_pax": 50},
}
DISCOUNT_TIERS = [(200, 0.08), (100, 0.05)]
TAX_RATE = 0.11
APPROVAL_LIMIT = 25_000_000


@dataclass
class ToolResult:
    name: str
    ok: bool
    data: dict = field(default_factory=dict)
    message: str = ""
    citations: list[str] = field(default_factory=list)


TOOL_SCHEMAS = [
    {
        "name": "get_recipe_cost",
        "description": "Hitung HPP per porsi dan margin kotor sebuah menu dari resep dan harga bahan aktif.",
        "parameters": {
            "type": "object",
            "properties": {"menu": {"type": "string", "description": "Nama menu, mis. 'nasi goreng'"}},
            "required": ["menu"],
        },
    },
    {
        "name": "check_stock",
        "description": "Cek stok bahan dan status reorder pada outlet aktif.",
        "parameters": {
            "type": "object",
            "properties": {"ingredient": {"type": "string", "description": "Nama bahan, mis. 'ayam'"}},
            "required": ["ingredient"],
        },
    },
    {
        "name": "get_sales_summary",
        "description": "Ringkas penjualan outlet: omzet, jumlah pesanan, menu terlaris, void.",
        "parameters": {
            "type": "object",
            "properties": {"days": {"type": "integer", "minimum": 1, "maximum": 90, "default": 7}},
        },
    },
    {
        "name": "draft_quote",
        "description": "Buat draft penawaran catering: subtotal, diskon volume, PPN 11%, total, DP.",
        "parameters": {
            "type": "object",
            "properties": {
                "pax": {"type": "integer", "minimum": 1},
                "package": {"type": "string", "enum": ["hemat", "premium", "executive"]},
                "event": {"type": "string", "description": "Jenis acara, mis. 'pernikahan'"},
            },
            "required": ["pax"],
        },
    },
    {
        "name": "list_low_stock",
        "description": "Daftar bahan yang stoknya di bawah reorder level atau habis.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "search_knowledge",
        "description": "Cari SOP internal (refund, catering, alergen, shift, POS) dan kembalikan kutipan bersitasi.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "dept": {"type": "string", "enum": ["finance", "sales", "kitchen", "ops"]},
            },
            "required": ["query"],
        },
    },
]


@dataclass
class Context:
    conn: sqlite3.Connection
    kb: KnowledgeBase
    outlet_id: str
    staff_id: str


def _menu_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM menu_item ORDER BY name").fetchall()


def resolve_menu(conn: sqlite3.Connection, text: str) -> sqlite3.Row | None:
    q = norm(text)
    if not q:
        return None
    rows = _menu_rows(conn)
    for row in rows:
        if q == norm(row["name"]) or q == row["id"].replace("_", " "):
            return row
    best, best_len = None, 0
    for row in rows:
        tokens = norm(row["name"]).split()
        for n in range(len(tokens), 1, -1):
            prefix = " ".join(tokens[:n])
            if re.search(rf"\b{re.escape(prefix)}\b", q) and n > best_len:
                best, best_len = row, n
                break
    if best:
        return best
    q_tokens = set(q.split())
    scored = []
    for row in rows:
        name = norm(row["name"])
        score = difflib.SequenceMatcher(None, q, name).ratio()
        overlap = len(q_tokens & set(name.split())) / max(len(q_tokens), 1)
        scored.append((max(score, overlap * 0.9), row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1] if scored and scored[0][0] >= 0.55 else None


def resolve_ingredient(conn: sqlite3.Connection, text: str) -> sqlite3.Row | None:
    q = norm(text)
    if not q:
        return None
    rows = conn.execute("SELECT * FROM ingredient ORDER BY name").fetchall()
    for row in rows:
        if q == norm(row["name"]):
            return row
    best, best_len = None, 0
    for row in rows:
        tokens = norm(row["name"]).split()
        for n in range(len(tokens), 0, -1):
            prefix = " ".join(tokens[:n])
            if re.search(rf"\b{re.escape(prefix)}\b", q) and n > best_len:
                best, best_len = row, n
                break
    if best:
        return best
    q_tokens = [t for t in q.split() if t not in {"stok", "sisa", "berapa", "cek", "bahan"}]
    scored = []
    for row in rows:
        score = difflib.SequenceMatcher(None, " ".join(q_tokens), norm(row["name"])).ratio()
        scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1] if scored and scored[0][0] >= 0.6 else None


def get_recipe_cost(ctx: Context, menu: str) -> ToolResult:
    row = resolve_menu(ctx.conn, menu)
    if row is None:
        return ToolResult("get_recipe_cost", False, {"menu": menu}, f"Menu '{menu}' tidak ditemukan di daftar harga.")
    parts = ctx.conn.execute(
        """SELECT i.name, i.unit, i.unit_cost_idr, r.qty
           FROM recipe r JOIN ingredient i ON i.id = r.ingredient_id
           WHERE r.menu_id = ? ORDER BY i.unit_cost_idr * r.qty DESC""",
        (row["id"],),
    ).fetchall()
    if not parts:
        return ToolResult("get_recipe_cost", False, {"menu": row["name"]}, f"Resep {row['name']} belum tercatat.")
    cost = sum(p["unit_cost_idr"] * p["qty"] for p in parts)
    margin = row["sell_price_idr"] - cost
    lines = [
        {
            "ingredient": p["name"],
            "qty": p["qty"],
            "unit": p["unit"],
            "cost_idr": round(p["unit_cost_idr"] * p["qty"]),
        }
        for p in parts
    ]
    top = ", ".join(f"{l['ingredient']} {rupiah(l['cost_idr'])}" for l in lines[:3])
    message = (
        f"HPP {row['name']} {rupiah(cost)} per porsi dari harga jual {rupiah(row['sell_price_idr'])}. "
        f"Food cost {pct(cost / row['sell_price_idr'] * 100)} dan margin kotor {rupiah(margin)} per porsi "
        f"({pct(margin / row['sell_price_idr'] * 100)}). Tiga bahan termahal: {top}."
    )
    return ToolResult(
        "get_recipe_cost",
        True,
        {
            "menu": row["name"],
            "sell_price_idr": row["sell_price_idr"],
            "cost_idr": round(cost),
            "margin_idr": round(margin),
            "margin_pct": round(margin / row["sell_price_idr"] * 100, 2),
            "lines": lines,
        },
        message,
    )


def check_stock(ctx: Context, ingredient: str) -> ToolResult:
    row = resolve_ingredient(ctx.conn, ingredient)
    if row is None:
        return ToolResult("check_stock", False, {"ingredient": ingredient}, f"Bahan '{ingredient}' tidak ada di master stok.")
    if row["stock_qty"] <= 0:
        status, label = "out", "habis"
    elif row["stock_qty"] <= row["reorder_level"]:
        status, label = "low", "di bawah reorder level"
    else:
        status, label = "ok", "aman"
    message = (
        f"Stok {row['name']} {qty(row['stock_qty'])} {row['unit']} di outlet ini, status {label}. "
        f"Reorder level {qty(row['reorder_level'])} {row['unit']}."
    )
    return ToolResult(
        "check_stock",
        True,
        {
            "ingredient": row["name"],
            "stock_qty": row["stock_qty"],
            "unit": row["unit"],
            "reorder_level": row["reorder_level"],
            "status": status,
        },
        message,
    )


def get_sales_summary(ctx: Context, days: int = 7) -> ToolResult:
    anchor = ctx.conn.execute("SELECT MAX(created_at) AS d FROM orders").fetchone()["d"]
    end = date.fromisoformat(str(anchor)[:10])
    start = end - timedelta(days=max(1, days) - 1)
    rows = ctx.conn.execute(
        """SELECT o.menu_id, m.name, SUM(o.qty) AS qty, SUM(o.total_idr) AS revenue
           FROM orders o JOIN menu_item m ON m.id = o.menu_id
           WHERE o.outlet_id = ? AND o.status = 'paid' AND date(o.created_at) BETWEEN ? AND ?
           GROUP BY o.menu_id ORDER BY qty DESC""",
        (ctx.outlet_id, start.isoformat(), end.isoformat()),
    ).fetchall()
    void = ctx.conn.execute(
        """SELECT COUNT(*) AS n FROM orders WHERE outlet_id = ? AND status = 'void'
           AND date(created_at) BETWEEN ? AND ?""",
        (ctx.outlet_id, start.isoformat(), end.isoformat()),
    ).fetchone()["n"]
    if not rows:
        return ToolResult("get_sales_summary", False, {"days": days}, "Belum ada transaksi pada periode ini.")
    revenue = sum(r["revenue"] for r in rows)
    qty = sum(r["qty"] for r in rows)
    top = rows[0]
    message = (
        f"Penjualan outlet {ctx.outlet_id} {start.strftime('%d/%m')}-{end.strftime('%d/%m')}: "
        f"omzet {rupiah(revenue)} dari {qty} item. Terlaris {top['name']} ({top['qty']} porsi). "
        f"Transaksi void {void}."
    )
    return ToolResult(
        "get_sales_summary",
        True,
        {
            "outlet": ctx.outlet_id,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "revenue_idr": revenue,
            "items_sold": qty,
            "top_item": top["name"],
            "top_qty": top["qty"],
            "void_count": void,
            "by_item": [dict(r) for r in rows],
        },
        message,
    )


def draft_quote(ctx: Context, pax: int, package: str = "hemat", event: str = "") -> ToolResult:
    key = norm(package).replace("paket", "").strip() or "hemat"
    if key not in PACKAGES:
        key = "hemat"
    pkg = PACKAGES[key]
    if pax < pkg["min_pax"]:
        return ToolResult(
            "draft_quote",
            False,
            {"pax": pax, "package": key},
            f"{pkg['label']} minimal {pkg['min_pax']} pax. Untuk {pax} pax, tawarkan paket lain atau buat penawaran custom lewat manager.",
        )
    subtotal = pax * pkg["price"]
    rate = 0.0
    if key != "executive":
        rate = next((r for threshold, r in DISCOUNT_TIERS if pax >= threshold), 0.0)
    discount = round(subtotal * rate)
    net = subtotal - discount
    tax = round(net * TAX_RATE)
    total = net + tax
    dp = round(total / 2)
    approval = total > APPROVAL_LIMIT
    lines = [
        f"{pax} pax x {rupiah(pkg['price'])} = {rupiah(subtotal)}",
        f"Diskon volume {int(rate * 100)}% = -{rupiah(discount)}",
        f"Subtotal = {rupiah(net)}",
        f"PPN 11% = {rupiah(tax)}",
        f"Total = {rupiah(total)}",
        f"DP 50% = {rupiah(dp)}, sisa {rupiah(total - dp)} paling lambat H-2",
    ]
    message = (
        f"Draft penawaran {pkg['label']}{' untuk ' + event if event else ''}: "
        + "; ".join(lines)
        + f". Penawaran berlaku 7 hari. {'Perlu approval manager penjualan karena total di atas Rp25.000.000.' if approval else 'Tidak perlu approval manager.'}"
    )
    return ToolResult(
        "draft_quote",
        True,
        {
            "package": pkg["label"],
            "pax": pax,
            "unit_price_idr": pkg["price"],
            "subtotal_idr": subtotal,
            "discount_rate": rate,
            "discount_idr": discount,
            "tax_idr": tax,
            "total_idr": total,
            "dp_idr": dp,
            "approval_required": approval,
            "valid_days": 7,
            "event": event,
        },
        message,
    )


def list_low_stock(ctx: Context) -> ToolResult:
    rows = ctx.conn.execute(
        "SELECT * FROM ingredient WHERE stock_qty <= reorder_level ORDER BY (stock_qty - reorder_level) ASC"
    ).fetchall()
    if not rows:
        return ToolResult("list_low_stock", True, {"items": []}, "Semua bahan di atas reorder level.")
    items = [
        {"ingredient": r["name"], "stock_qty": r["stock_qty"], "unit": r["unit"], "reorder_level": r["reorder_level"]}
        for r in rows
    ]
    listing = ", ".join(f"{i['ingredient']} {qty(i['stock_qty'])} {i['unit']}" for i in items)
    return ToolResult("list_low_stock", True, {"items": items}, f"Bahan di bawah reorder level: {listing}.")


def search_knowledge(ctx: Context, query: str, dept: str | None = None) -> ToolResult:
    results = ctx.kb.search(query, dept=dept, top_k=3)
    if not results:
        return ToolResult("search_knowledge", False, {"query": query}, "Tidak ada SOP yang cocok.")
    top = results[0]
    passages = [
        {
            "id": c.id,
            "title": c.title,
            "text": c.text,
            "score": c.score,
            "raw": c.raw,
            "coverage": c.coverage,
            "unknown": c.unknown,
        }
        for c in results
    ]
    return ToolResult(
        "search_knowledge",
        True,
        {
            "query": query,
            "passages": passages,
            "score": top.score,
            "raw": top.raw,
            "coverage": top.coverage,
            "unknown": top.unknown,
            "dept": top.dept,
        },
        top.text,
        citations=[f"{c.title}" for c in results],
    )


def run(name: str, args: dict, ctx: Context) -> ToolResult:
    try:
        if name == "get_recipe_cost":
            return get_recipe_cost(ctx, str(args.get("menu", "")))
        if name == "check_stock":
            return check_stock(ctx, str(args.get("ingredient", "")))
        if name == "get_sales_summary":
            return get_sales_summary(ctx, int(args.get("days", 7)))
        if name == "list_low_stock":
            return list_low_stock(ctx)
        if name == "draft_quote":
            return draft_quote(ctx, int(args.get("pax", 0)), str(args.get("package", "hemat")), str(args.get("event", "")))
        if name == "search_knowledge":
            return search_knowledge(ctx, str(args.get("query", "")), args.get("dept"))
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        return ToolResult(name, False, {"error": str(exc)}, f"Argumen tool tidak valid: {exc}")
    return ToolResult(name, False, {}, f"Tool '{name}' tidak dikenal.")


def schema_json() -> str:
    return json.dumps(TOOL_SCHEMAS, ensure_ascii=False, indent=2)
