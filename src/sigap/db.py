from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS outlet (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ingredient (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, unit TEXT NOT NULL,
  unit_cost_idr REAL NOT NULL, stock_qty REAL NOT NULL, reorder_level REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS menu_item (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, sell_price_idr INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS recipe (
  menu_id TEXT NOT NULL, ingredient_id TEXT NOT NULL, qty REAL NOT NULL,
  PRIMARY KEY (menu_id, ingredient_id)
);
CREATE TABLE IF NOT EXISTS knowledge (
  id TEXT PRIMARY KEY, dept TEXT NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
  id TEXT PRIMARY KEY, outlet_id TEXT NOT NULL, created_at TEXT NOT NULL, channel TEXT NOT NULL,
  menu_id TEXT NOT NULL, qty INTEGER NOT NULL, total_idr INTEGER NOT NULL, status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session (
  staff_id TEXT NOT NULL, outlet_id TEXT NOT NULL, state TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY (staff_id, outlet_id)
);
CREATE TABLE IF NOT EXISTS handoff (
  id TEXT PRIMARY KEY, staff_id TEXT NOT NULL, outlet_id TEXT NOT NULL, reason TEXT NOT NULL,
  summary TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL
);
"""

OUTLETS = [
    ("kemang", "Aitelor Kitchen Kemang", "Jakarta Selatan"),
    ("senopati", "Aitelor Kitchen Senopati", "Jakarta Selatan"),
]

DEPT_DEFAULT = "ops"


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(fh)]


def seed(conn: sqlite3.Connection, data_dir: str | Path) -> None:
    """Idempotent seed. Safe to call on every boot; existing rows are kept."""
    data_dir = Path(data_dir)
    if conn.execute("SELECT COUNT(*) FROM menu_item").fetchone()[0]:
        return

    conn.executemany("INSERT INTO outlet VALUES (?,?,?)", OUTLETS)

    for r in _rows(data_dir / "ingredients.csv"):
        conn.execute(
            "INSERT INTO ingredient VALUES (?,?,?,?,?,?)",
            (r["id"], r["name"], r["unit"], float(r["unit_cost_idr"]), float(r["stock_qty"]), float(r["reorder_level"])),
        )

    for r in _rows(data_dir / "menu.csv"):
        conn.execute(
            "INSERT INTO menu_item VALUES (?,?,?,?)",
            (r["id"], r["name"], r["category"], int(r["sell_price_idr"])),
        )

    for r in _rows(data_dir / "recipes.csv"):
        conn.execute(
            "INSERT INTO recipe VALUES (?,?,?)",
            (r["menu_id"], r["ingredient_id"], float(r["qty"])),
        )

    for r in _rows(data_dir / "orders.csv"):
        conn.execute(
            "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)",
            (r["id"], r["outlet_id"], r["created_at"], r["channel"], r["menu_id"], int(r["qty"]), int(r["total_idr"]), r["status"]),
        )

    for path in sorted((data_dir / "knowledge").glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        title, _, body = text.partition("\n")
        conn.execute(
            "INSERT INTO knowledge VALUES (?,?,?,?)",
            (path.stem, path.stem.split("-")[0], title.lstrip("# ").strip(), body.strip()),
        )

    conn.commit()
