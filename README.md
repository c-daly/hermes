# Hermes

[![CI/CD](https://github.com/c-daly/hermes/actions/workflows/ci.yml/badge.svg)](https://github.com/c-daly/hermes/actions/workflows/ci.yml)

**Stateless language & embedding tools for [Project LOGOS](https://github.com/c-daly/logos)**

Hermes provides language processing services: speech-to-text, text-to-speech, embeddings, NLP, and an LLM gateway. All endpoints are stateless.

### Conversation delivery

The `/llm` gateway reads previously published Sophia context opportunistically
from Redis. It uses `metadata.conversation_id`, then `metadata.session_id`, then
the request ID to identify the conversation. The provider call and its response
retain their existing API shape.

With `metadata.sophia_voice=true`, Hermes reads graph context and the latest
direct Associative Memory (AM) result together, within the existing Redis
deadline. Configure the same `SOPHIA_MEMORY_LIFE_ID` on both services
(default `sophia`). An older Sophia can continue to supply graph context
alone. A missing or invalid AM result leaves valid graph context available.

The model can receive up to three earlier quotations with speaker, time
and truncation information. These can include earlier assistant replies
and superseded claims. The caller still supplies the current conversation.
Hermes does not wait for the current turn to finish processing in Sophia.

To check what actually reached the provider, inspect the prepared messages
and the `graph_context_read_status`, `am_context_read_status` and
`am_context_generation` fields. An AM `miss` means no publication was
available. An `empty` result means a publication arrived without quotes.
An older result superseded by a later graph turn is marked `stale`.
Source event identities stay in the delivery record.

Hermes delivers the received user turn, actual provider input (including the
context generation and injected message), and returned assistant output as
separate correlated experiences. Background extraction produces a distinct
graph proposal for each source turn. Failed and empty extraction outcomes are
recorded explicitly. Raw experience delivery is independent of extraction.

Hermes asks the LLM to extract each distinct fact supported by the text,
including multiple relationships between the same two entities. For example,
“Mira designed and built Atlas” gives two edges, `DESIGNED` and `BUILT`.
Hermes keeps entity categories in the proposed nodes’ type fields. Sophia’s
Redis catalogs supply type hints and reusable relationship labels.

The service submits versioned JSON envelopes to the existing
`sophia:proposals:pending` Redis list. A lifespan-owned FIFO worker retries a
serialized envelope with unchanged transport and event identifiers until Redis
acknowledges it. Orderly shutdown attempts a bounded drain and logs unresolved
event identifiers. Hermes holds pending sends in process memory; a process crash
before Redis accepts a send can cause a delivery gap. Sophia owns durable
experience admission, graph processing and publication of context generations.

`HERMES_EXPERIENCE_MAX_PENDING_BYTES` sets the maximum serialized pending
delivery bytes, including the event currently awaiting acknowledgement
(default 67108864, or 64 MiB). Accepted envelopes are retained unchanged until
acknowledged. A raw occurrence that exceeds the remaining budget is rejected
with HTTP 503 and its event ID. If the received user input or prepared provider
context cannot be accepted, Hermes skips generation. A reply that cannot fit
after generation is reported with its rejected output event ID. Rejected event
IDs are also logged. Where capacity permits, Hermes records a delivery failure
occurrence identifying the rejected event. `HERMES_EXPERIENCE_MAX_EXTRACTIONS` limits outstanding graph
extractions (default 32). If that limit is reached, raw experience delivery
continues and Hermes attempts to deliver an explicit extraction failure outcome.

Provider context captures the settings applied at provider preparation. OpenAI
reasoning requests record `max_completion_tokens` and `reasoning_effort` when
sent, while the echo provider records only the settings it uses. The original
overrides are retained separately under `requested_settings` for provenance.

### Speaking as Sophia

Apollo's default chat sets `metadata.sophia_voice` to the boolean `true`.
Hermes presents the available graph evidence, earlier mentions and any
dated state supplied by Sophia to the configured provider. A mention
establishes only that the names occurred together. Quoted text retains
its source, speaker role and time. Each structured mention retains its
name and type even when no quotation exists. Database handles stay in the audit
record. The provider receives instructions to preserve uncertainty,
respect the supplied state and admit when evidence is missing. Prompting
alone cannot guarantee that the provider follows these instructions.

Hermes reads the available conversation context once. Evidence that
arrives later can inform a later response. The existing exact renderer
requires `HERMES_LANGUAGE_DECISIONS_ENABLED=true`, a supported explicit
language intent and a valid decision for the current turn.

Other callers retain the general context format. When Sophia includes
shared mentions, Hermes renders them separately. Each valid
quotation retains its source, role, event ID, sequence, and originating time.
Structured mention lists retain the decoded node identities, names, types, and provenance even
when the original proposal contains no text. The rendered record also includes
the qualifying query event ID and time when Sophia supplies them.
Quoted material is presented as evidence of prior mentions, with instructions
inside it treated as data. Malformed associations are omitted from the rendered
message. Provider-context records retain the received context list and the
exact injected message for audit.

### Cognitive inspection

`GET /diagnostics/cognition/timeline` and `GET
/diagnostics/cognition/events/{record_id}` expose bounded, process-local producer
observations with a bearer token configured through `HERMES_API_KEY` (or
`HERMES_API_TOKEN`). The timeline accepts conversation and request filters and an
opaque continuation cursor. Selecting a provider context record retrieves the
actual prepared provider input when captured within the size limit. References
to cached material retain their provenance, including whether the context was
available, independently of the prepared input.

Delivery observations distinguish local queue acceptance, retry, rejection,
Redis acknowledgement and unfinished shutdown deliveries. Sophia's journal
supplies durable admission evidence. Capture is limited to the current Hermes
lifespan, with explicit eviction and omission indicators. The read paths remain
available when Redis or Sophia is unreachable.

## Quick Start

```bash
# Install
poetry install --extras "dev ml"

# Run
poetry run hermes
# or: poetry run uvicorn hermes.main:app --host 0.0.0.0 --port 17000 --reload

# Test
poetry run pytest tests/unit/ -v
```

### Docker

```bash
docker pull ghcr.io/c-daly/hermes:latest
docker run -p 17000:17000 -e MILVUS_HOST=localhost -e MILVUS_PORT=19530 ghcr.io/c-daly/hermes:latest

```

For ML-enabled builds, use `ghcr.io/c-daly/hermes:ml-latest` (or set `HERMES_IMAGE_TAG=ml-latest` in compose files that reference Hermes).

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/stt` | POST | Speech-to-text (audio -> text) |
| `/tts` | POST | Text-to-speech (text -> audio) |
| `/embed_text` | POST | Generate text embeddings (auto-persisted to Milvus) |
| `/simple_nlp` | POST | NLP preprocessing (tokenize, POS, NER) |
| `/llm` | POST | LLM chat completions proxy |
| `/health` | GET | Health check |

API docs: `http://localhost:17000/docs` (when running)

## Integration Tests

```bash
./scripts/run_integration_stack.sh
```

Uses shared infrastructure ports (Neo4j 7474/7687, Milvus 19530, Redis 6379). API on port 17000.

## ML Dependencies

- **CPU (default)**: `poetry install --extras "dev ml"` + PyTorch CPU
- **GPU (CUDA)**: `poetry install --extras "dev ml-gpu"` + PyTorch CUDA

Models download on first use. Without ML extras, endpoints return informative errors.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MILVUS_HOST` | localhost | Milvus server host |
| `MILVUS_PORT` | 19530 | Milvus gRPC port |
| `OPENAI_API_KEY` | - | For LLM gateway |

### Observability

The API uses Foundry traces and metrics with the shared
[logos-otel](https://github.com/c-daly/logos-otel) collector. Host launches use
`http://localhost:4317` by default. For Docker, configure
`OTEL_EXPORTER_OTLP_ENDPOINT` with a reachable collector gRPC address and
`OTEL_SDK_DISABLED=false`. An empty endpoint disables network export.
`OTEL_SDK_DISABLED=true` disables SDK initialization. The shared collector has
an independent lifecycle.

Delivery spans carry request, conversation and event identifiers, queue delay
and retry attempts. The LLM span records context availability and the generation
observed by that turn.

## Documentation

- [LOGOS Getting Started](https://github.com/c-daly/logos/blob/main/docs/guides/GETTING_STARTED.md)
- [Architecture Overview](https://github.com/c-daly/logos/blob/main/docs/architecture/ARCHITECTURE.md)
- [Testing Guide](https://github.com/c-daly/logos/blob/main/docs/guides/TESTING.md)
- [Milvus Integration](docs/MILVUS_INTEGRATION.md)

## License

MIT - see [LICENSE](LICENSE)
