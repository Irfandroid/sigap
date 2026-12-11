"""Generate the Indonesian voice fixtures used by the demo (dev-only, not a runtime dependency).

    pip install edge-tts
    python scripts/make_voice_samples.py
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import edge_tts

OUT = Path(__file__).resolve().parents[1] / "samples"
VOICE = "id-ID-GadisNeural"

LINES = {
    "01-stok.mp3": "Euh, tolong cek stok ayam fillet.",
    "02-hpp.mp3": "Kalau yang tadi, berapa HPP nasi goreng?",
    "03-penawaran.mp3": "Buat penawaran catering dua ratus pax paket premium.",
    "04-refund.mp3": "Refund tujuh ratus lima puluh ribu, boleh langsung kasir proses?",
}


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in LINES.items():
        await edge_tts.Communicate(text, VOICE).save(str(OUT / name))
        print("wrote", name)


if __name__ == "__main__":
    asyncio.run(main())
