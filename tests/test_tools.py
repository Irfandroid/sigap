from __future__ import annotations

from sigap import tools


def _ctx(agent):
    return tools.Context(agent.conn, agent.kb, "kemang", "staff-test")


def test_recipe_cost_matches_recipe_and_price(agent):
    res = tools.get_recipe_cost(_ctx(agent), "nasi goreng")
    assert res.ok
    assert res.data["menu"] == "Nasi Goreng Kampung"
    assert res.data["cost_idr"] == 8300
    assert res.data["margin_idr"] == 23700
    assert res.data["lines"][0]["ingredient"] == "Telur"


def test_unknown_menu_does_not_invent_numbers(agent):
    res = tools.get_recipe_cost(_ctx(agent), "pizza truffle")
    assert not res.ok
    assert "tidak ditemukan" in res.message.lower()
    assert res.data["menu"] == "pizza truffle"


def test_stock_status_flags_reorder(agent):
    low = tools.check_stock(_ctx(agent), "cabai")
    assert low.ok and low.data["status"] == "low"
    ok = tools.check_stock(_ctx(agent), "ayam fillet")
    assert ok.data["status"] == "ok"
    assert ok.data["stock_qty"] == 18


def test_low_stock_list_is_sorted_and_complete(agent):
    res = tools.list_low_stock(_ctx(agent))
    names = [i["ingredient"] for i in res.data["items"]]
    assert "Cabai merah" in names and "Kopi bubuk" in names
    assert len(names) == 2


def test_quote_applies_volume_discount_tax_and_dp(agent):
    res = tools.draft_quote(_ctx(agent), pax=200, package="premium")
    d = res.data
    assert d["subtotal_idr"] == 13_000_000
    assert d["discount_idr"] == 1_040_000
    assert d["tax_idr"] == 1_315_600
    assert d["total_idr"] == 13_275_600
    assert d["dp_idr"] == 6_637_800
    assert d["approval_required"] is False


def test_quote_executive_has_no_discount_and_needs_approval(agent):
    d = tools.draft_quote(_ctx(agent), pax=300, package="executive").data
    assert d["discount_idr"] == 0
    assert d["total_idr"] == 28_305_000
    assert d["approval_required"] is True


def test_quote_rejects_below_minimum(agent):
    res = tools.draft_quote(_ctx(agent), pax=30)
    assert not res.ok
    assert "minimal 50 pax" in res.message
