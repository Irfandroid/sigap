from __future__ import annotations

import json


def test_retrieval_finds_refund_policy_with_coverage(agent):
    hits = agent.kb.search("refund di atas 500 ribu siapa yang approve", top_k=2)
    assert hits
    assert hits[0].title == "Refund dan pembatalan"
    assert hits[0].coverage > 0
    assert "manager" in hits[0].text.lower()


def test_gibberish_has_no_relevant_evidence(agent):
    hits = agent.kb.search("asdf qwerty zxcv", top_k=1)
    assert not hits or hits[0].coverage < 0.3


def test_citation_points_to_the_document(agent):
    hits = agent.kb.search("suhu chiller", top_k=1)
    assert hits[0].title.startswith("Halal")


def test_trace_is_written_and_masked(agent):
    agent.ask("Hubungi 081234567890 soal refund 750 ribu")
    records = agent.tracer.records()
    assert records and records[-1]["text_masked"].count("[PHONE]") == 1
    assert "081234567890" not in json.dumps(records)
