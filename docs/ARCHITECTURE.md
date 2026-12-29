# `knowledge` Architecture

`knowledge` is a general-purpose service for extracting, versioning, storing, and searching knowledge from text, JSON, images, and video. Domain-specific fields and extraction rules are defined by versioned `Extraction Profiles` rather than hardcoded into the database schema.

---

## 1. High-Level Overview

The service runs as a single Go binary (`backend/cmd/knowledge`) backed by PostgreSQL (`pgvector`). The extraction queue, batch state, and event log live transactionally in PostgreSQL — no external message brokers or object storage are required.

```mermaid
flowchart LR
    Clients["Producers & Consumers"] --> HTTP["HTTP/JSON API"]
    HTTP --> Core["Knowledge Core"]
    Core --> DB[("PostgreSQL (pgvector)")]
    DB --> Worker["Extraction Worker (sync / batch)"]
    Worker --> LLM["OpenAI-compatible LLM / VLM API"]
    Worker --> Core
```

| Package | Responsibility |
| --- | --- |
| `backend/cmd/knowledge` | Env/flag configuration, worker mode selection, graceful shutdown |
| `backend/internal/httpapi` | REST HTTP/JSON API |
| `backend/internal/knowledge` | Revision diffing, invalidation, temporal search, extraction workers |
| `backend/internal/llmclient` | OpenAI-compatible Chat Completions (LLM/VLM extraction and universal LLM search query parsing) and Batch API client |
| `backend/internal/db` | `sqlc`-generated PostgreSQL query layer |

---

## 2. Data Model

The schema is organized into three logical layers.

### 2.1. Documents and Reusable Content

Content is stored immutably by `content_hash` and reused across documents and revisions.

```mermaid
erDiagram
    documents ||--o{ document_revisions : "revision history"
    document_revisions ||--o{ revision_contents : "revision items"
    contents ||--o{ revision_contents : "content_hash"
```

### 2.2. Facts, Evidences, and Search Indexes

Content-scoped facts (`content_facts`) are cached once per hash. Document-scoped assertions (`document_facts`) are versioned with validity intervals `[valid_from, valid_to)` and backed by `fact_evidences`.

```mermaid
erDiagram
    contents ||--o{ content_facts : "cached facts"
    content_facts ||--o{ fact_evidences : "source"
    documents ||--o{ document_facts : "valid_from / valid_to"
    document_facts ||--o{ fact_evidences : "evidences"
    document_facts ||--o{ embeddings : "pgvector"
```

### 2.3. Extraction Queue, Batches, and Events

```mermaid
erDiagram
    extraction_batches ||--o{ extraction_batch_items : "items"
    extraction_batches ||--o{ extraction_jobs : "batch_id"
    extraction_jobs ||--o{ extraction_batch_items : "job_id"
    documents ||--o{ knowledge_events : "seq / txid"
```

### Key Schema Invariants
- **Idempotent revisions:** `UNIQUE (document_id, source_revision)`.
- **Single active fact per assertion:** `UNIQUE (document_id, fact_key, value_fingerprint) WHERE valid_to IS NULL`.
- **Queue deduplication:** `UNIQUE (dedupe_key) WHERE status IN ('pending', 'running', 'batched')`.

---

## 3. Revisions, Invalidation, and Stale-Result Protection

### 3.1. Revision Ingestion (Single DB Transaction)

```mermaid
flowchart LR
    In["POST /revisions"] --> Diff["Diff hashes (added / kept / removed)"]
    Diff --> Inv["Revoke evidences & close unsupported facts"]
    Inv --> Cache{"Cached content_facts?"}
    Cache -->|"Yes"| Mat["Materialize facts immediately"]
    Cache -->|"No"| Queue["Enqueue extraction_jobs"]
    Mat --> Evt["Append document.ingested"]
    Queue --> Evt
```

- Facts that still have at least one surviving evidence (`kept`) stay active.
- Facts with zero active evidences are closed immediately (`valid_to = now()`), before new content finishes processing.
- Revision-scoped `deterministic` evidences (`content_hash IS NULL`) from prior revisions are superseded when a new revision arrives (while content-scoped deterministic facts follow their `content_hash` lifecycle, and external/manual facts survive across revisions).
- Soft-deleted documents re-materialize cached facts cleanly on reactivation (`added` hashes) instead of treating prior hashes as `kept`.
- Optional `source_sequence`, `source_updated_at`, and `expected_revision` protect against out-of-order revisions (`409 Conflict`).
- Active `document_fact_suppressions` (key-level or value-level) block automated profiles and deterministic revisions from reviving manually overridden or retracted facts.

### 3.2. Applying Asynchronous Extraction Results

```mermaid
flowchart LR
    Res["Extraction Result"] --> Save["Store content_facts"]
    Save --> Check{"content_hash in current revision?"}
    Check -->|"Yes"| Apply["Update document_facts + facts.updated"]
    Check -->|"No"| Stale["Skip (stale), never revive facts"]
```

---

## 4. Asynchronous Extraction (`sync`, `batch`, and `hybrid`)

The worker mode is selected at startup via `LLM_MODE` (`sync` | `batch` | `hybrid` | `disabled`) or the `-llm-mode` flag. In `hybrid` mode both workers run simultaneously: profiles with `execution_mode: "batch"` are routed to `BatchExtractionWorker`, while profiles with `execution_mode: ""` or `"sync"` run on `ExtractionWorker` (with configurable `LLM_SYNC_CONCURRENCY`).

Supported profile extractors (configured via `extraction_profiles.config.extractor`):
- `llm` *(default)* — universal LLM extraction for `text` and `json` using the canonical `{"facts": [...]}` structured output (`json_schema` or `json_object`), with optional `max_tokens` and `require_verbatim_excerpt: true` quote grounding.
- `vlm` — multimodal image extraction (`media_ref` passed as `image_url`, or downloaded over HTTP(S), GIF/WebP-normalized to PNG, and base64-inlined when `inline_image: true`), with optional `max_tokens`.
- `json_rules` — deterministic dot-path / array (`[*]`) rule mapping for `json` content; runs synchronously during `IngestRevision` and locally during backfill without LLM calls.

For text extraction, `strict_fact_specs: true` derives the model's key vocabulary from `fact_specs` and requires `allowed_scopes` and `require_verbatim_excerpt: true`. Both workers use the same JSON schema and validate the result again before storage. Each item supplies a key, scope, polarity, excerpt, confidence and exactly one of `value_text` or `value_num`. The worker derives the type. A text value embeds together with its key. A number may have a range endpoint and a unit.

- A spec can constrain `enum`, `value_aliases`, `negative_values` and `excerpt_pattern`. The pattern checks support in the quote and cannot create facts. A `date_key` separates calendar dates from status values, preserving a missing year as `--MM-DD`.
- Each member of `units` has its own `unit`, bounds, optional `integer` requirement and `aliases` with optional scale. Conversion applies to both endpoints. The worker rejects missing or unknown units for dimensional values. With `unique_per_unit`, distinct conflicting amounts in a single scope and unit are omitted.
- A quote that differs only by whitespace, bold delimiters, styled Unicode letters or accent composition in whole words can be resolved to a unique original span. Storage always receives the contiguous original text. Confidence is a model estimate. Missing scores, unknown keys and unsupported values are discarded. A nonempty response with no valid facts triggers a retry. Both workers append optional `retry_user_prompt` guidance to the user prompt on subsequent attempts. An explicit empty array is a valid result.

Profiles can optionally scope applicability via `config.sources`, `config.roles`, and `config.mime_types` (enforced consistently during `IngestRevision`, `BackfillProfile`, and broadcast `ApplyContentExtraction`). `extract_facts` jobs are deduplicated by `(content_hash, profile_name, profile_version)` and broadcast their results to all active matching documents referencing that `content_hash`.

`prefer_new_documents` selects the newest documents by first ingestion time, reserving roughly one fifth of a batch for the oldest ready jobs. Single-item batches prefer the newest document. Both selections respect retry delays, attempt limits and row locks. Profiles without the flag retain FIFO ordering.

Producers select images and perform visual matching before ingestion. Knowledge
deduplicates exact content hashes and runs VLM extraction on the supplied images.
Image embeddings are neither requested nor written here. Historical batch plans
can still finish using their persisted identifiers. Migration 15 and its old
cache remain available for non-destructive export during the transition.

Fact embeddings (`embed_fact`) reuse cached vectors from `fact_embedding_cache` by `(model, dims, text_hash)`, deduplicate identical texts within each batch, and emit `embeddings.updated` events per affected document. Document snapshots report per-kind extraction and embedding readiness via `processing`.

All completed extractions (including 0-fact results) are cached in `content_extractions`. When a newer version of the same profile is applied to a `(document_id, content_hash)`, previous-version evidences are revoked and unsupported facts are closed (`profile_superseded`) atomically inside `ApplyContentExtraction` (zero-downtime replacement).

### 4.1. Job Lifecycle (`extraction_jobs`)

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running : sync (60s lease)
    pending --> batched : batch
    pending --> cancelled : operator cancel
    cancelled --> pending : operator retry
    running --> completed
    running --> stale
    running --> pending : retry / lease expired
    running --> failed : 4xx / max_attempts
    failed --> pending : operator retry
    batched --> completed
    batched --> stale
    batched --> pending : item or batch failure
    batched --> failed : max_attempts
```

### 4.2. Crash-Safe Batch Lifecycle (`extraction_batches`)

Each step is persisted in PostgreSQL before the next network call. After a crash or `504 Gateway Timeout` during submission, `PollOnce` checks `GET /v1/batches/{id}` first to avoid duplicate submissions.

```mermaid
stateDiagram-v2
    [*] --> collecting : claim jobs & save requests
    collecting --> prepared : /v1/batches/prepare
    prepared --> uploaded : /v1/files (jsonl)
    uploaded --> in_progress : GET or POST /v1/batches
    in_progress --> completed
    in_progress --> failed : failed / expired (jobs -> pending)
    completed --> imported : download output -> ApplyContentExtraction
```

---

## 5. Search and Three-Valued Logic (Kleene K3)

`POST /v1/search` supports both structured `condition` trees and natural-language `query` strings (EN / RU / VI), combined with `source` / `sources`, caller-supplied `document_ids` candidate scoping, `fact_keys` / `fact_key_prefix` vector scoping, `ids_only` compact responses (up to `limit=50000`), and `as_of` temporal snapshots (`valid_from <= as_of AND (valid_to IS NULL OR valid_to > as_of)`).

For natural-language queries:
1. **Persistent `query_parser_cache` + Singleflight** coalesces concurrent identical queries and skips LLM / `/v1/embeddings` calls on cache hits across restarts.
2. **Universal LLM Query Parser** calls an OpenAI-compatible Chat Completions model (`response_format: json_schema` or `json_object`, `temperature: 0`) to produce a domain-agnostic boolean `QueryAST` with `and`/`or`/`not` combinators, atomic semantic/categorical `fact` leaves, and open-schema numeric `cmp` leaves (`fact`, `op`, `value`, `value_max`, `unit`, plus fallback `text`).
3. **Unified `RETRIEVAL_QUERY` Batch + Open-Schema Resolution** embeds all uncached `fact` leaves, `cmp` attribute names, and fallback phrases in one `/v1/embeddings` batch, dynamically resolves `cmp` leaves against observed `(fact_key, unit)` pairs (`OpenNumericResolver`) and low-cardinality categorical `fact` leaves (`ResolveCategory`) with automatic vector fallback.
4. **Multi-Phase Candidate Narrowing, Filtered HNSW & Provenance Enrichment** pushes exact typed predicates (`eq`, `gt`, `gte`, `lt`, `lte`, `between`, `in`, `contains`) into SQL indexes, narrows candidate `document_id`s through structural filters before positive and `NOT` vector branches (evaluating exact cosine similarity over candidates, or using `hnsw.iterative_scan = 'strict_order'` for global 768d ANN), supports separate `negative_similarity` thresholds and `include_partial` ranking (`full_count` / `partial_count`), and enriches returned `matches` with source provenance (`content_hash`, `content_kind`, `media_ref`, `excerpt`).

```mermaid
flowchart LR
    NL["NL Query (any language/domain)"] --> LLM["Universal LLM Parser (json_schema)"]
    LLM --> AST["Validated QueryAST (bool + fact + cmp)"]
    AST --> Emb["Batch Leaf Embeddings (768d)"]
    Emb --> Open["OpenNumeric / ResolveCategory"]
    Open --> Vec["Parallel pgvector / HNSW + Scalar"]
    P1["Typed Facts / Hash"] --> Bool["Boolean Engine (K3 / Exclude)"]
    Vec --> Bool
    Bool --> Out["document_id + state + score + matches"]
```

Negation semantics are controlled via `not_mode`:
- `kleene` (default for structured `condition`): missing evidence evaluates to `unknown`, and `NOT(unknown) = unknown`.
- `exclude` (default for natural-language `query`): set-complement negation over the search scope, excluding documents where the negated predicate matched.

| `A` | `NOT A` | `A AND matched` | `A AND unknown` | `A AND not_matched` | `A OR matched` | `A OR unknown` | `A OR not_matched` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `matched` | `not_matched` | `matched` | `unknown` | `not_matched` | `matched` | `matched` | `matched` |
| `unknown` | `unknown` | `unknown` | `unknown` | `not_matched` | `matched` | `unknown` | `unknown` |
| `not_matched` | `matched` | `not_matched` | `not_matched` | `not_matched` | `matched` | `unknown` | `not_matched` |

---

## 6. Stateless Event Stream Without MVCC Gaps

Consumers store their own cursors and poll `GET /v1/events?after=<seq>&limit=<n>`.

```mermaid
sequenceDiagram
    participant T1 as Transaction T1 (seq=10)
    participant T2 as Transaction T2 (seq=11)
    participant Reader as GET /v1/events?after=0

    T1->>T1: INSERT seq=10 (uncommitted)
    T2->>T2: INSERT seq=11 + COMMIT
    Reader-->>Reader: txid < pg_snapshot_xmin() -> 0 events (waits for T1)
    T1->>T1: COMMIT
    Reader-->>Reader: returns [seq=10, seq=11] with no gaps
```

---

## 7. HTTP API and Runtime Configuration

### Endpoints
| Method & Path | Description |
| --- | --- |
| `GET /healthz` | Health check (pings PostgreSQL, returns `503` if unavailable; always unauthenticated) |
| `GET /metrics` | Prometheus metrics (HTTP request counters/histograms, worker job/error metrics, live queue depth) |
| `GET /v1/documents` | Cursor-paginated document list (`source`, `after_id`, `limit`, `include_deleted`) with MVCC-safe `snapshot_event_seq` watermark |
| `POST /v1/documents/batch` | Batch-fetch document snapshots in input order with optional `fact_keys`, `include_contents`, `include_facts`, `include_evidences`, `as_of` |
| `POST /v1/documents/{id}/revisions` | Ingest revision, diff content, enforce monotonic ordering, invalidate facts, enqueue jobs |
| `GET /v1/documents/{id}` | Document snapshot (`?as_of=RFC3339`, `?history=true`) including active suppressions |
| `DELETE /v1/documents/{id}` | Soft-delete document and close all active facts |
| `POST /v1/documents/{id}/facts` | Assert external enrichment or manual facts (with `replace_keys`, `replace_all`, and `override` suppression) |
| `POST /v1/documents/{id}/suppressions`, `DELETE /v1/documents/{id}/suppressions/{suppression_id}` | Suppress a specific fact (`fact_id` or `fact_key`+`value_fingerprint`) or whole `fact_key`, and lift suppressions |
| `POST /v1/extractions` | Apply external extraction results (with stale protection) |
| `PUT /v1/profiles`, `GET /v1/profiles` | Manage versioned Extraction Profiles (`llm`, `vlm`, `json_rules`) |
| `POST /v1/profiles/{name}/{version}/backfill` | Trigger explicit backfill over existing documents (zero-downtime replacement) |
| `POST /v1/embeddings` | Store fact vector embeddings (`target_kind = "fact"`) |
| `POST /v1/search` | Combined search (NL LLM + batch embeddings, open numeric/category, exact, vector, temporal, 3VL) |
| `POST /v1/search/parse` | Parse a natural-language query into a recursive boolean `QueryAST` via LLM |
| `GET /v1/events` | Cursor-based event stream (`after`, `limit`, `type`, `document_id`) |
| `GET /v1/jobs`, `GET /v1/jobs/{id}` | Inspect `extraction_jobs` queue (`status`, `job_kind`, `document_id`, `profile_name`, `limit`, `offset`) + status counts |
| `POST /v1/jobs/{id}/retry`, `POST /v1/jobs/retry` | Reset `failed` / `cancelled` jobs back to `pending` (with active `dedupe_key` conflict protection) |
| `POST /v1/jobs/{id}/cancel`, `POST /v1/jobs/cancel` | Cancel `pending` jobs (single or filtered bulk) |
| `GET /v1/batches`, `GET /v1/batches/{id}` | Inspect `extraction_batches` (`status`, `profile_name`, `limit`, `offset`) and batch items (`?include_requests=true`) |

### Environment Variables
| Variable | Default | Description |
| --- | --- | --- |
| `DATABASE_URL` | `postgres://knowledge:knowledge@127.0.0.1:55433/knowledge?sslmode=disable` | PostgreSQL connection string |
| `HTTP_ADDR` | `127.0.0.1:8080` | HTTP server listen address (in `worker` role, set `disabled` to omit `/healthz` and `/metrics` listener) |
| `KNOWLEDGE_ROLE` | `all` | Process role: `all` \| `api` \| `worker` (or `-role` flag) |
| `AUTO_MIGRATE` | `false` | Apply embedded `goose` SQL migrations automatically on startup (`true` in `compose.yaml`; also `knowledge migrate`) |
| `API_KEY` / `API_KEYS` | *(empty)* | Optional Bearer token(s) (comma-separated in `API_KEYS`) protecting `/v1/*` and `/metrics` |
| `HTTP_READ_TIMEOUT` | `30s` | HTTP server `ReadTimeout` |
| `HTTP_WRITE_TIMEOUT` | `3m` | HTTP server `WriteTimeout` |
| `HTTP_IDLE_TIMEOUT` | `60s` | HTTP server `IdleTimeout` |
| `SHUTDOWN_TIMEOUT` | `30s` | Graceful shutdown budget for HTTP server and in-flight background workers |
| `LLM_INTERACTIVE_TIMEOUT` | `30s` | HTTP timeout for interactive search query parser and query embedder |
| `LLM_WORKER_TIMEOUT` | `4m` | HTTP timeout for sync/batch extraction worker API calls |
| `EMBEDDING_WORKER_TIMEOUT` | `5m` | HTTP timeout for background `embed_fact` worker `/v1/embeddings` calls |
| `LLM_BASE_URL` | *(empty)* | OpenAI-compatible API base URL; worker stays disabled if empty |
| `LLM_API_KEY` | *(empty)* | Interactive Bearer token (used by realtime query parser, and worker fallback) |
| `LLM_WORKER_API_KEY` | `LLM_API_KEY` | Background worker Bearer token (separates background extraction priority from interactive search) |
| `LLM_MODEL` | *(empty)* | Default extraction model (overridable per profile via `config.model`) |
| `LLM_MODE` | `sync` | Worker mode: `sync` \| `batch` \| `hybrid` \| `disabled` (or `-llm-mode` flag) |
| `LLM_SYNC_CONCURRENCY` | `1` | Parallel sync extraction worker goroutines |
| `LLM_BATCH_MIN_SIZE` | `1` | Minimum pending jobs per profile before submitting a batch (overridden by `LLM_BATCH_MAX_WAIT`) |
| `LLM_BATCH_SIZE` | `100` | Max jobs per batch |
| `LLM_BATCH_MAX_WAIT` | `0s` | Max wait time for oldest pending job before flushing a batch smaller than `LLM_BATCH_MIN_SIZE` |
| `LLM_BATCH_MAX_OPEN` | `0` | Max concurrent open (unimported) batches (`0` = unlimited) |
| `LLM_BATCH_COLLECT_INTERVAL` | `15s` | Batch collection interval |
| `LLM_BATCH_POLL_INTERVAL` | `10s` | Batch polling and import interval |
| `EMBEDDING_MODEL` | *(empty)* | Enables independent `embed_fact` worker for active `statement`/`string` facts (with cache dedup & idle backfill) |
| `EMBEDDING_BASE_URL` | `LLM_BASE_URL` | Base URL for `POST /v1/embeddings` (falls back to `LLM_BASE_URL`) |
| `EMBEDDING_API_KEY` | `LLM_API_KEY` | Interactive Bearer token for query embeddings |
| `EMBEDDING_WORKER_API_KEY` | `EMBEDDING_API_KEY` | Background Bearer token for `embed_fact` worker (falls back to `EMBEDDING_API_KEY` -> `LLM_WORKER_API_KEY`) |
| `EMBEDDING_DIMS` | `768` | Requested embedding vector dimensionality |
| `EMBEDDING_BATCH_SIZE` | `32` | Max `embed_fact` jobs per `/v1/embeddings` request (capped at 64) |
| `EMBEDDING_POLL_INTERVAL` | `2s` | Polling interval when no `embed_fact` jobs are pending |
| `SEARCH_PARSER_ENABLED` | `true` | Enable server-side universal LLM query parser (`POST /v1/search`, `POST /v1/search/parse`) |
| `SEARCH_LLM_BASE_URL` | `LLM_BASE_URL` | Base URL for realtime LLM query parser (falls back to `LLM_BASE_URL`) |
| `SEARCH_LLM_API_KEY` | `LLM_API_KEY` | Interactive Bearer token for realtime LLM query parser (falls back to `LLM_API_KEY`) |
| `SEARCH_LLM_MODEL` | `LLM_MODEL` | Model name for realtime LLM query parser (falls back to `LLM_MODEL`) |
| `SEARCH_LLM_RESPONSE_FORMAT` | `json_schema` | Structured output mode for query parser (`json_schema` \| `json_object`) |
| `SEARCH_LLM_MAX_TOKENS` | `512` | Max output tokens for query parser completions |

---

## 8. Target Modular Search Core & Read-Only Consumer Topologies

To allow public search and subscription consumers to run on separate, low-RAM hosts while keeping the `knowledge` write core private, the search engine is designed to be extracted into a reusable Go package (`pkg/searchcore`) with an optional standalone binary (`cmd/searchd`).

### 8.1. Unidirectional Data Flow Across Separate Hosts

Data flows strictly in one direction from ingestion to read-only search replicas. Downstream search or fan-out consumers never write back to `knowledge`.

```mermaid
flowchart LR
    Producers["Remote Producers & Extraction Workers"] -->|"Write API (private)"| Core["knowledge Core (private host)"]
    Core -->|"Read-only cursor event stream (facts + halfvec embeddings)"| Consumer["Public Consumer / Read Node (embedded pkg/searchcore or standalone searchd)"]
    Clients["Interactive & API Clients (optional client-side ML hints)"] -->|"Public API"| Consumer
```

- **Private Core (`knowledge`):** owns canonical document revisions, extraction queues, temporal history, and fact/embedding generation. Remote producers and workers push revisions, extractions, and embeddings over a private network; end users never connect to `knowledge` directly.
- **Read-Only Search Projection (`pkg/searchcore`):** replicates only the active search slice — active documents, active facts, deduplicated `halfvec` fact embeddings, and safe provenance references — into a local PostgreSQL/`pgvector` index (or connects read-only to the primary database when co-located). Revision history, job queues, and raw ingestion payloads are not replicated.
- **Embeddable Library or Standalone Service:** downstream Go services can import `pkg/searchcore` directly (single process, single index for both ad-hoc search and continuous-query percolation) or point a `SearchBackend` interface at a remote `cmd/searchd` instance via `SEARCHD_URL` without changing API contracts.

### 8.2. Internal Module Boundaries

| Module | Dependencies | Responsibility |
| --- | --- | --- |
| `pkg/searchcore/queryplan` | Pure Go (zero DB/HTTP deps) | `QueryAST`, `QueryComparison`, `Condition`, tree validator, and hybrid progressive resolver. |
| `pkg/searchcore/index` | `pgx` / `pgvector` | Read-only 3VL boolean evaluator, candidate narrowing, HNSW vector search, and local ephemeral query caches (`query_parser_cache`, `query_embedding_cache`). |
| `pkg/searchcore/projector` | HTTP cursor client + `index` | Pull-based unidirectional sync from `GET /v1/events` (carrying active facts and precomputed `halfvec` embeddings) into `index`. |
| `pkg/searchcore/percolator` | `queryplan` + `index` | Reverse-matches each newly ingested/updated document's active facts and embeddings against compiled subscription `Condition`s in memory (zero ML inference per incoming event). |
| `cmd/searchd` | `pkg/searchcore` | Thin read-only HTTP server (`POST /v1/search`, `POST /v1/search/plan`, `GET /healthz`, `GET /metrics`) with optional ML fallback providers (`ParserLLM` and `Embedder` independently toggleable). |

### 8.3. Hybrid Progressive Query Execution (`client_hints`)

To offload interactive ML compute to browser or edge clients without blocking users while client models warm up, `POST /v1/search` supports progressive `client_hints` alongside existing `query` and `condition` fields:

```json
{
  "query": "balcony and air conditioner",
  "client_hints": {
    "ast": null,
    "vector_space": "embeddinggemma-2-768",
    "vectors": { "balcony": [0.01, "..."] }
  }
}
```

The planner (`resolveHybridNLQuery`) automatically completes only the stages the client did not finish:

| Level | Client Provides | Server (`searchcore`) Executes | Behavior When Server ML Is Disabled |
| --- | --- | --- | --- |
| **0 (Raw NL)** | `query` only | LLM Parser → leaf embeddings → OpenNumeric/Category → `pgvector` | If Parser is disabled: single-vector `Embed(query)`; if Embedder is also disabled: error. |
| **1 (AST-only)** | `client_hints.ast` | Skips LLM Parser; runs leaf embeddings (reusing server cache) → OpenNumeric/Category → `pgvector` | Requires server Embedder (unless vectors are also supplied). |
| **2 (Embedder-only)** | `query` + `client_hints.vectors` | Runs LLM Parser (if enabled) and reuses matching client vectors, embedding only missing leaves → `pgvector` | If Parser is disabled: runs single-vector search directly from `client_hints.vectors[query]` (**0 server ML**). |
| **3 (Full client)** | Pre-built vector `condition` | Validates tree shape, vector dimensions, finiteness, and unit L2 norm → `pgvector` (**0 server ML**) | Works with **0 server ML**. |

### 8.4. Validation, Cache Isolation, and Observability

- **Cache-poisoning protection:** untrusted client-supplied `ast` and `vectors` are strictly request-scoped and **never written** into shared `query_parser_cache` or `query_embedding_cache`. Only server-computed outputs populate shared caches.
- **Strict input guards:** `ValidateClientHints` enforces max AST depth, max node/vector count, vector-space compatibility, finite floats, exact dimensionality (`768`), and unit L2 norm (`|norm - 1| < 0.02`).
- **Stage telemetry:** search responses expose `Server-Timing` and optional execution trace metadata (`parser: client|server|cache|skipped|disabled`, `embeddings: client|server|cache|mixed|skipped|disabled`) so operators can track client offload ratio and per-stage latency.
