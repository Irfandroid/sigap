from __future__ import annotations

from sigap.pii import mask


def test_masks_phone_email_nik():
    text = "Hubungi 081234567890 atau mirfan@example.com, NIK 3671010101010001."
    out = mask(text)
    assert "081234567890" not in out
    assert "mirfan@example.com" not in out
    assert "3671010101010001" not in out
    assert "[PHONE]" in out and "[EMAIL]" in out and "[NIK]" in out


def test_keeps_amounts_readable():
    assert mask("refund Rp750.000") == "refund Rp750.000"
