# `knowledge` Architecture

`knowledge` is a general-purpose service for extracting, versioning, storing, and searching knowledge from text, JSON, images, and video. Domain-specific fields and extraction rules are defined by versioned `Extraction Profiles` rather than hardcoded into the database schema.

---

## 1. High-Level Overview

The service runs as a single Go binary (`backend/cmd/knowledge`) backed by PostgreSQL (`PostGIS` + `pgvector`). The extraction queue, batch state, and event log live transactionally in PostgreSQL — no external message brokers or object storage are required.

```mermaid
flowchart LR
    Clients["Producers & Consumers"] --> HTTP["HTTP/JSON API"]
    HTTP --> Core["Knowledge Core"]
    Core --> DB[("PostgreSQL (PostGIS + pgvector)")]
    DB --> Worker["Extraction Worker (sync / batch)"]
    Worker --> LLM["OpenAI-compatible LLM / GLiNER API"]
    Worker --> Core
```

| Package | Responsibility |
| --- | --- |
| `backend/cmd/knowledge` | Env/flag configuration, worker mode selection, graceful shutdown |
| `backend/internal/httpapi` | REST HTTP/JSON API |
| `backend/internal/knowledge` | Revision diffing, invalidation, temporal search, extraction workers |
| `backend/internal/llmclient` | OpenAI-compatible Chat Completions (including GLiNER) and Batch API client |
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

### 3.2. Applying Asynchronous Extraction Results

```mermaid
flowchart LR
    Res["Extraction Result"] --> Save["Store content_facts"]
    Save --> Check{"content_hash in current revision?"}
    Check -->|"Yes"| Apply["Update document_facts + facts.updated"]
    Check -->|"No"| Stale["Skip (stale), never revive facts"]
```

---

## 4. Asynchronous Extraction (`sync` and `batch`)

The worker mode is selected at startup via `LLM_MODE` (`sync` | `batch` | `disabled`) or the `-llm-mode` flag.

Supported profile extractors (configured via `extraction_profiles.config.extractor`):
- `gliner` — text extraction via GLiNER schema.
- `llm` — universal LLM extraction for `text` and `json` using the canonical `{"facts": [...]}` structured output (`json_schema` or `json_object`).
- `vlm` — multimodal image extraction (`media_ref` passed as `image_url`, or downloaded over HTTP(S) and base64-inlined when `inline_image: true`).
- `json_rules` — deterministic dot-path / array (`[*]`) rule mapping for `json` content; runs synchronously during `IngestRevision` and locally during backfill without LLM calls.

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

`POST /v1/search` supports both structured `condition` trees and natural-language `query` strings (EN / RU / VI), which can be combined with `source` scoping and `as_of` temporal snapshots (`valid_from <= as_of AND (valid_to IS NULL OR valid_to > as_of)`).

For natural-language queries:
1. **GLiNER2.5 Multi** extracts domain-agnostic polarity spans (`wanted condition`, `excluded condition`, `alternative condition`) in a single call (`include_spans: true`).
2. **Unified `RETRIEVAL_QUERY` Batch + Span Reconciliation** embeds all uncached inter-span connectors, paren prefix words, and query leaves in one `/v1/embeddings` call, classifies operators against 5 universal English prototypes (`OR`, `NOT`, `AND`, `NOUN`, `PREP`) with zero language dictionaries, merges prepositional spans (e.g. `"Лестница на второй этаж"`), recovers uncovered negated modifiers (e.g. `"без ошибок базы"` -> `NOT("ошибок базы")`), and builds an arbitrary-depth recursive AST over balanced parentheses.
3. **Parallel Vector Search & Exact Candidate-Scoped `NOT`** evaluates positive branches concurrently against PostgreSQL (`pgvector` + partial 768d HNSW index), then evaluates `NOT` branches via exact cosine similarity over the narrowed candidate document IDs to prevent ANN `top_k` recall false positives.

```mermaid
flowchart LR
    NL["NL Query (EN/RU/VI)"] --> GLiNER["GLiNER2.5 Multi (spans)"]
    GLiNER --> AST["Deterministic AST Builder"]
    AST --> Emb["Batch Leaf Embeddings (768d)"]
    Emb --> Vec["Parallel pgvector / HNSW"]
    P1["Typed Facts / Geo / Hash"] --> Bool["Boolean Engine (K3 / Exclude)"]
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
| `GET /healthz` | Health check (pings PostgreSQL, returns `503` if unavailable) |
| `POST /v1/documents/{id}/revisions` | Ingest revision, diff content, invalidate facts, enqueue jobs |
| `GET /v1/documents/{id}` | Document snapshot (`?as_of=RFC3339`, `?history=true`) |
| `DELETE /v1/documents/{id}` | Soft-delete document and close all active facts |
| `POST /v1/extractions` | Apply external extraction results (with stale protection) |
| `PUT /v1/profiles`, `GET /v1/profiles` | Manage versioned Extraction Profiles (`gliner`, `llm`, `vlm`, `json_rules`) |
| `POST /v1/profiles/{name}/{version}/backfill` | Trigger explicit backfill over existing documents (zero-downtime replacement) |
| `POST /v1/embeddings` | Store fact vector embeddings (`target_kind = "fact"`) |
| `POST /v1/search` | Combined search (NL GLiNER + batch embeddings, exact, spatial, vector, temporal, 3VL) |
| `POST /v1/search/parse` | Parse a natural-language query into a recursive boolean `QueryAST` via GLiNER2.5 |
| `GET /v1/events` | Cursor-based event stream (`after`, `limit`, `type`, `document_id`) |
| `GET /v1/jobs`, `GET /v1/jobs/{id}` | Inspect `extraction_jobs` queue (`status`, `job_kind`, `document_id`, `profile_name`, `limit`, `offset`) + status counts |
| `POST /v1/jobs/{id}/retry`, `POST /v1/jobs/retry` | Reset `failed` / `cancelled` jobs back to `pending` (with active `dedupe_key` conflict protection) |
| `POST /v1/jobs/{id}/cancel`, `POST /v1/jobs/cancel` | Cancel `pending` jobs (single or filtered bulk) |
| `GET /v1/batches`, `GET /v1/batches/{id}` | Inspect `extraction_batches` (`status`, `profile_name`, `limit`, `offset`) and batch items (`?include_requests=true`) |

### Environment Variables
| Variable | Default | Description |
| --- | --- | --- |
| `DATABASE_URL` | `postgres://knowledge:knowledge@127.0.0.1:55433/knowledge?sslmode=disable` | PostgreSQL connection string |
| `HTTP_ADDR` | `127.0.0.1:8080` | HTTP server listen address |
| `LLM_BASE_URL` | *(empty)* | OpenAI-compatible API base URL; worker stays disabled if empty |
| `LLM_API_KEY` | *(empty)* | Bearer token |
| `LLM_MODEL` | `fastino/gliner2.5-multi-v1` | Default model |
| `LLM_MODE` | `sync` | Worker mode: `sync` \| `batch` \| `disabled` (or `-llm-mode` flag) |
| `LLM_BATCH_SIZE` | `100` | Max jobs per batch |
| `LLM_BATCH_COLLECT_INTERVAL` | `15s` | Batch collection interval |
| `LLM_BATCH_POLL_INTERVAL` | `10s` | Batch polling and import interval |
| `EMBEDDING_MODEL` | *(empty)* | Enables independent `embed_fact` worker for active `statement`/`string` facts (with idle background backfill) |
| `EMBEDDING_BASE_URL` | `LLM_BASE_URL` | Base URL for `POST /v1/embeddings` (falls back to `LLM_BASE_URL`) |
| `EMBEDDING_API_KEY` | `LLM_API_KEY` | Bearer token for embeddings API (falls back to `LLM_API_KEY`) |
| `EMBEDDING_DIMS` | `768` | Requested embedding vector dimensionality |
| `EMBEDDING_BATCH_SIZE` | `32` | Max `embed_fact` jobs per `/v1/embeddings` request (capped at 64) |
| `EMBEDDING_POLL_INTERVAL` | `2s` | Polling interval when no `embed_fact` jobs are pending |
| `SEARCH_GLINER_MODEL` | `LLM_MODEL` | GLiNER model name for realtime query parsing (`POST /v1/search`, `POST /v1/search/parse`) |
| `SEARCH_GLINER_THRESHOLD` | `0.35` | Span confidence threshold for GLiNER query parsing |
