from __future__ import annotations


def test_cost_answer_is_grounded_in_tool_data(agent):
    result = agent.ask("Berapa HPP nasi goreng kampung?")
    assert result.intent == "cost"
    assert "Rp8.300" in result.answer
    assert result.tool_results[0]["name"] == "get_recipe_cost"
    assert result.handoff_id is None
    assert result.confidence >= 0.8


def test_follow_up_uses_session_context(agent):
    agent.ask("Cek stok ayam fillet", staff_id="s1")
    first = agent.ask("Berapa HPP es kopi susu?", staff_id="s2")
    assert first.intent == "cost"
    follow = agent.ask("Kalau margin menu yang tadi berapa?", staff_id="s2")
    assert follow.intent == "cost"
    assert "Es Kopi Susu" in follow.answer


def test_out_of_domain_creates_human_handoff(agent):
    result = agent.ask("Hitung PPh 21 karyawan bulan ini")
    assert result.handoff_id is not None
    assert result.confidence < 0.55
    assert "tiket" in result.answer.lower()
    assert agent.handoffs()[0]["id"] == result.handoff_id


def test_missing_slot_asks_instead_of_creating_ticket(agent):
    result = agent.ask("HPP-nya berapa?")
    assert result.needs_clarification is True
    assert result.handoff_id is None
    assert "?" in result.answer


def test_unknown_menu_is_reported_not_invented(agent):
    result = agent.ask("Berapa HPP pizza truffle?")
    assert "tidak ditemukan" in result.answer.lower()
    assert "Rp" not in result.answer


def test_quote_never_lets_the_model_do_arithmetic(agent):
    result = agent.ask("Buat penawaran catering 200 pax paket premium")
    assert result.tool_results[0]["data"]["total_idr"] == 13_275_600
    assert "Rp13.275.600" in result.answer
