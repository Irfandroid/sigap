# SIGAP â€” voice-first operations agent for multi-outlet F&B

Staff speak into a phone; the agent answers from the outlet's own data and SOPs, and hands the
request to a human when it is not sure. Built as the working slice of a department-agent platform:
tool calling over business data, cited knowledge retrieval, per-staff context, human handoff, and
an evaluation harness that gates releases.

Indonesian is the primary language. Numbers, prices, and policy thresholds always come from code
and a database â€” never from the model.

## What is actually implemented

| Capability | Where |
| --- | --- |
| Voice in: local Whisper, domain hotwords, alias correction, filler and number cleanup | `src/sigap/voice.py` |
| Function calling: 6 tools with JSON schemas, argument validation, graceful failure | `src/sigap/tools.py` |
| Agent: intent routing, tool execution, sentence-level answers, session memory per staff + outlet | `src/sigap/agent.py` |
| Knowledge: BM25 retrieval over SOPs, optional embedding fusion, document-level citation | `src/sigap/retrieval.py` |
| Confidence gate: out-of-domain and weak-grounding requests become handoff tickets | `src/sigap/agent.py` |
| Observability: JSONL trace per request, PII masked before it is written | `src/sigap/obs.py`, `src/sigap/pii.py` |
| LLM adapters: OpenAI, Gemini, Anthropic (model routes, tools compute) | `src/sigap/llm.py` |
| API + demo UI | `src/sigap/api.py`, `src/sigap/static/index.html` |
| Evaluation: 40-case golden set, 16 held-out phrasings, voice fixtures, CI thresholds | `eval/` |

Tools: `get_recipe_cost`, `check_stock`, `list_low_stock`, `get_sales_summary`, `draft_quote`,
`search_knowledge`.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pip install -e ".[voice]"                          # optional, local speech-to-text

python -m sigap.cli demo                           # scripted multi-turn conversation
python -m sigap.cli serve                          # http://127.0.0.1:8000
python -m sigap.cli ask "Buat penawaran 200 pax paket premium"
python -m sigap.cli ask --audio samples/03-penawaran.mp3
```

```bash
python eval/run_eval.py --set golden --check
python eval/run_eval.py --set heldout --check
SIGAP_AUDIO=1 python eval/voice_eval.py
python -m pytest
```

## Architecture

```
 mic â”€â”€â–º faster-whisper â”€â”€â–º transcript cleanup â”€â”€â–º intent router
                                                        â”‚
                          â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                          â–¼                             â–¼                           â–¼
                   business tools                 SOP retrieval                no match
              (SQLite: menu, recipe,        (BM25 + optional embeddings,     or weak evidence
               stock, orders, session)       citations, dept filter)               â”‚
                          â”‚                             â”‚                           â”‚
                          â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â–º answer â”€â”€â”€â”€â”€â”€â”€â”€â”˜                           â”‚
                                            â”‚                                       â–¼
                                    confidence gate â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â–º handoff ticket
                                            â”‚                            (open queue, masked)
                                            â–¼
                                    JSONL trace: latency, tokens, cost, tools, PII-masked text
```

The planner is swappable:

- `SIGAP_LLM=offline` (default): deterministic rules. Reproducible, zero-cost, used by CI.
- `SIGAP_LLM=openai|gemini|anthropic` + `SIGAP_API_KEY`: the model chooses the intent and tool
  calls, with the tool schemas passed natively. It still never does arithmetic: quotes, costs and
  stock come from SQL, and unknown tools are dropped before execution.

## Measured, not claimed

Golden set â€” 40 Indonesian requests across cost, stock, sales, quotes, SOP policy, handoff,
clarification. Run on this machine, offline planner:

| Metric | Result |
| --- | --- |
| Intent accuracy | 100% |
| Tool-call accuracy | 100% |
| Required-fact coverage | 100% |
| Handoff precision / recall | 100% / 100% |
| Clarification accuracy | 100% |
| Latency p50 / p95 | 2 ms / 6 ms |

Held-out set â€” 16 phrasings written after the agent worked, never used for tuning: same metrics,
100% across intent, tools, facts, handoff, clarification. Full tables and per-case answers:
[`eval/report.md`](eval/report.md), [`eval/report-heldout.md`](eval/report-heldout.md).

Voice fixtures â€” four Indonesian recordings through faster-whisper `base` (int8, CPU) plus the
correction layer:

| Metric | Result |
| --- | --- |
| Raw WER | 42.1% |
| Corrected WER (what the agent consumes) | 3.6% |
| Intent accuracy | 100% |
| Task-fact accuracy | 100% |

The raw number is the interesting one: ASR mangles exactly the domain nouns (`checkstok`,
`Riffan`, `200 peks`). Hotwords plus a small alias/lexicon layer fix them; the pipeline is tested
on real audio, not just typed text. See [`eval/voice-report.md`](eval/voice-report.md).

Tests: 33 passing, 4 audio tests skipped unless `SIGAP_AUDIO=1`.

## Design decisions

**The model routes, the code computes.** Classification and tool selection can be probabilistic.
Money, tax, discounts, and stock thresholds cannot. Every figure in an answer is a field returned
by a tool, which is also why an unknown menu produces "not found" instead of a plausible price.

**Cite or escalate.** SOP answers carry the document title. If the query shares too few content
words with the corpus, or contains too many words that appear nowhere in it, confidence drops
below the threshold and a handoff ticket is created instead of an answer. An approval question
about a Rp750.000 refund is answered by policy; a payroll question is not.

**Retrieval at document level, answers at clause level.** Five short SOPs; chunking them into
300-character fragments dropped the clause that governed the answer. The retriever scores
documents (BM25, title-weighted, optional cosine fusion with embeddings when configured) and
returns the section whole. `coverage` and `unknown` are logged on every run so retrieval quality
can be inspected per request.

**Traces are a product feature.** Each request writes intent, tools, ok/failed flags, confidence,
latency, token counts, per-request cost, and the masked text. Phone numbers, emails, NIKs, and
card-like sequences are masked before the write.

## Layout

```
src/sigap/      agent, tools, retrieval, voice, llm adapters, api, obs, pii
data/           seeded SQLite dataset: 19 ingredients, 8 menus, recipes, orders, 5 SOPs
eval/           golden + held-out JSONL, runner, reports, voice eval
tests/          33 unit/integration tests
samples/        Indonesian voice fixtures (generated, see scripts/)
```

## Limitations

- The offline planner is rule-based. It is strong on this domain and brittle outside it; the LLM
  path exists and is unit-tested with mocked HTTP, but has not been run against a live provider
  here because no API key is available on this machine.
- The evaluation sets are small and authored by me. 100% means the baseline is stable and
  regressions are caught, not that the agent generalizes.
- SQLite, single process, no auth or tenant isolation. A production version needs Postgres
  + pgvector, per-tenant row security, rate limits, and an audit log with retention.
- Voice fixtures are synthetic TTS, one speaker, no noise. Real staff audio will need a larger
  test set before trusting the WER.
- Cost accounting only applies when a provider is used; the offline planner is $0 by construction.

## Deploy

```bash
docker build -t sigap .
docker run -p 8000:8000 sigap
```

`render.yaml` is ready for a one-click Render deploy (free plan, health check on `/healthz`).
The demo UI is served at `/`; `POST /ask`, `POST /ask/audio`, `GET /handoffs`, `GET /metrics`.
