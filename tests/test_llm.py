from __future__ import annotations

from dataclasses import replace

from sigap.llm import LLMClient, parse_json_block


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_parse_json_block_tolerates_prose():
    assert parse_json_block('ok {"intent": "cost"} done') == {"intent": "cost"}
    assert parse_json_block("no json here") is None


def test_openai_tool_call_is_mapped_to_a_plan(monkeypatch, settings):
    monkeypatch.setattr(
        "sigap.llm.httpx.post",
        lambda *a, **k: _Resp(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "get_recipe_cost",
                                        "arguments": '{"menu": "nasi goreng"}',
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 18},
            }
        ),
    )
    client = LLMClient(replace(settings, llm_provider="openai", api_key="test-key", llm_model="gpt-4.1-mini"))
    plan = client.plan("hpp nasi goreng")
    assert plan is not None
    assert plan.intent == "cost"
    assert plan.calls == [{"name": "get_recipe_cost", "args": {"menu": "nasi goreng"}}]
    assert plan.tokens_in == 120 and plan.tokens_out == 18


def test_provider_error_falls_back_to_rules(monkeypatch, settings):
    def boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr("sigap.llm.httpx.post", boom)
    client = LLMClient(replace(settings, llm_provider="openai", api_key="test-key"))
    assert client.plan("hpp nasi goreng") is None
