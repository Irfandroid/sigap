from __future__ import annotations

import re
from dataclasses import dataclass

import difflib

FILLERS = {
    "eh", "ehm", "ehuh", "euh", "ayuh", "hmm", "tolong", "mohon", "kak", "ya", "dong", "deh",
    "sih", "nih", "coba", "mbak", "mas",
}

ALIASES = {
    "pex": "pax", "peks": "pax", "packs": "pax", "pack": "pax", "pacs": "pax", "px": "pax",
    "checkstok": "cek stok", "cekstok": "cek stok", "checkstop": "cek stok",
    "riffan": "refund", "refan": "refund", "ripan": "refund",
    "hp": "hpp", "hppnya": "hpp", "penawarn": "penawaran",
}

UNITS = {
    "nol": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6, "tujuh": 7,
    "delapan": 8, "sembilan": 9, "sepuluh": 10, "sebelas": 11, "seratus": 100, "seribu": 1000,
}

NUMBER_WORDS = set(UNITS) | {"belas", "puluh", "ratus", "ribu"}


CANON = {"seratus": "satu ratus", "seribu": "satu ribu", "sepuluh": "satu puluh", "sebelas": "satu belas"}


def words_to_number(text: str) -> int | None:
    """Parse an Indonesian number phrase: 'dua ratus lima puluh' -> 250."""
    raw = text.lower().split()
    if not raw or any(t not in NUMBER_WORDS for t in raw):
        return None
    tokens = " ".join(CANON.get(t, t) for t in raw).split()
    total, pending = 0, 0
    for t in tokens:
        if t in UNITS:
            pending += UNITS[t]
        elif t == "belas":
            pending = (pending or 1) + 10
        elif t == "puluh":
            pending = (pending or 1) * 10
        elif t == "ratus":
            total += (pending or 1) * 100
            pending = 0
        elif t == "ribu":
            total = (total + pending or 1) * 1000
            pending = 0
    return total + pending


def clean_transcript(text: str) -> str:
    """Voice cleanup: drop fillers, collapse whitespace, keep numbers intact."""
    text = text.strip()
    tokens = [t for t in re.split(r"\s+", text) if t]
    while tokens and re.sub(r"[^\w]", "", tokens[0].lower()) in FILLERS:
        tokens.pop(0)
    tokens = [t for t in tokens if re.sub(r"[^\w]", "", t.lower()) not in {"ehm", "hmm"}]
    cleaned = " ".join(tokens)
    cleaned = re.sub(r"\s+([,?.!])", r"\1", cleaned)
    return cleaned[:1].upper() + cleaned[1:] if cleaned else cleaned


def normalize_numbers(text: str) -> str:
    """Replace spelled-out quantities that precede a countable or money unit."""
    pattern = re.compile(
        r"\b((?:(?:nol|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas|belas|puluh|ratus|seratus)\s*)+)\s*(pax|orang|tamu|undangan|porsi|meja|pack|ribu|juta|miliar)\b",
        re.IGNORECASE,
    )

    def repl(m: re.Match[str]) -> str:
        value = words_to_number(m.group(1).strip())
        return f"{value} {m.group(2)}" if value is not None else m.group(0)

    return pattern.sub(repl, text)


def extract_pax(text: str) -> int | None:
    match = re.search(r"(\d{1,4})\s*(?:pax|orang|tamu|undangan|porsi|meja|pack)", text, re.IGNORECASE)
    return int(match.group(1)) if match else None


def normalize(text: str) -> str:
    text = text.replace("Rp.", "Rp").replace("Rp ", "Rp")
    return normalize_numbers(clean_transcript(text))


def fix_domain_terms(text: str, lexicon: set[str]) -> str:
    """Correct ASR slips against the product vocabulary (menus, ingredients, SOP terms)."""
    out: list[str] = []
    for raw in text.split():
        token = re.sub(r"[^\w]", "", raw.lower())
        if token in ALIASES:
            out.append(ALIASES[token])
        elif token.isdigit() or token in lexicon or len(token) < 4:
            out.append(raw)
        else:
            match = difflib.get_close_matches(token, lexicon, n=1, cutoff=0.84)
            out.append(match[0] if match else raw)
    return " ".join(out)


@dataclass
class Transcript:
    text: str
    language: str
    duration_s: float
    segments: list[dict]


def transcribe(path: str, model_size: str = "base", hotwords: str | None = None) -> Transcript:
    """Local STT. Optional dependency: pip install 'sigap[voice]'."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError("faster-whisper belum terpasang. Jalankan: pip install 'sigap[voice]'") from exc

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        path,
        language="id",
        vad_filter=True,
        beam_size=5,
        hotwords=hotwords,
    )
    segs = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]
    raw = " ".join(s["text"] for s in segs).strip()
    return Transcript(normalize(raw), getattr(info, "language", "id"), round(getattr(info, "duration", 0.0), 2), segs)
