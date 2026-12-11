from __future__ import annotations

import re


def rupiah(value: float) -> str:
    return "Rp" + f"{round(value):,}".replace(",", ".")


def pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%".replace(".", ",")


def qty(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def norm(text: str) -> str:
    text = text.lower().replace("_", " ")
    return re.sub(r"[^a-z0-9 ]+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return [t for t in norm(text).split() if t]
