from __future__ import annotations

import pytest

from sigap import voice


def test_indonesian_number_phrases():
    assert voice.words_to_number("dua ratus lima puluh") == 250
    assert voice.words_to_number("seratus dua puluh") == 120
    assert voice.words_to_number("lima ratus ribu") == 500_000
    assert voice.words_to_number("sembilan") == 9
    assert voice.words_to_number("bukan angka") is None


def test_normalize_number_words_before_unit():
    assert voice.normalize("bikin penawaran dua ratus pax") == "Bikin penawaran 200 pax"
    assert voice.extract_pax("buat 75 orang catering") == 75


def test_money_phrases_are_canonicalised():
    assert voice.normalize("refund tujuh ratus lima puluh ribu") == "Refund 750 ribu"


def test_clean_transcript_drops_fillers_and_keeps_meaning():
    assert voice.clean_transcript("eh tolong cek stok ayam") == "Cek stok ayam"
    assert voice.clean_transcript("hmm berapa HPP nasi goreng ya") == "Berapa HPP nasi goreng ya"


def test_pax_without_number_is_none():
    assert voice.extract_pax("buat penawaran catering dong") is None


def test_transcribe_without_optional_dependency_is_explicit(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", None)
    with pytest.raises(RuntimeError, match="faster-whisper"):
        voice.transcribe("missing.wav")
