# Knowledge

General-purpose service for extracting, versioning, storing, and searching knowledge from text, JSON, images, and video. Stores documents, revisions, temporal facts, and evidences. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for architecture and diagrams, and [docs/VLM_LOCAL_RESEARCH.md](docs/VLM_LOCAL_RESEARCH.md) for local VLM benchmarks and image-extraction optimization notes.

The core `knowledge` service is built with Go, PostgreSQL (`pgvector`), an HTTP/JSON API, and background extraction workers (`sync` and `batch` modes via an OpenAI-compatible Chat Completions / Batch API).

## HTTP API

- `GET /healthz` — health check (verifies PostgreSQL connectivity; always open even when Bearer auth is enabled)
- `GET /metrics` — Prometheus metrics (HTTP latency/counters, worker job outcomes/errors, and live PostgreSQL `extraction_jobs` / `extraction_batches` queue depth)
- `GET /v1/documents` — cursor-paginated document listing (`source`, `after_id`, `limit`, `include_deleted`) with MVCC-safe `snapshot_event_seq` watermark for consumer bootstrap
- `POST /v1/documents/batch` — batch-fetch multiple document snapshots in one transaction with optional projection (`fact_keys`, `include_contents`, `include_facts`, `include_evidences`, `include_embeddings`, `include_processing`, `as_of`); `include_embeddings: true` exports deduplicated `embedding_vectors` alongside fact `embeddings` references for downstream read-only replicas and percolators
- `POST /v1/documents/{id}/revisions` — ingest a document revision, enforce monotonic ordering (`source_sequence`, `source_updated_at`, `expected_revision`), diff content, immediately invalidate unsupported facts, and reuse cached `content_facts`
- `GET /v1/documents/{id}` — current document snapshot (`?as_of=RFC3339` for point-in-time snapshot, `?history=true` for full fact history) including `processing` readiness summary
- `DELETE /v1/documents/{id}` — delete document, revoke evidences, and close active facts
- `POST /v1/documents/{id}/facts` — attach external enrichment or manual facts with optional `replace_keys`, `replace_all`, and `override` suppression
- `POST /v1/documents/{id}/suppressions`, `DELETE /v1/documents/{id}/suppressions/{suppression_id}` — suppress a fact value or entire `fact_key` from automated extraction/backfill, and lift suppressions
- `POST /v1/extractions` — apply asynchronous extraction results (with stale-revision protection)
- `PUT /v1/profiles`, `GET /v1/profiles` — manage versioned Extraction Profiles (`llm`, `vlm`, `json_rules`) with optional `sources`, `roles`, and `mime_types` selectors
- `POST /v1/profiles/{name}/{version}/backfill` — trigger explicit backfill for a profile over existing active documents (with zero-downtime version replacement)
- `POST /v1/embeddings` — store fact vector embeddings (`pgvector`)
- `POST /v1/search` — universal search with natural-language LLM query parser (boolean `and`/`or`/`not`, semantic/categorical `fact` leaves, open-schema numeric `cmp` leaves) + batch embeddings (with persistent parser/embedding cache & singleflight), progressive hybrid `client_hints` (`ast`, `vectors`, `vector_space`) with `plan_trace` and `Server-Timing`, `sources` / `document_ids` candidate scoping, typed filters (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `between`, `contains`, `in`), `fact_keys` / `fact_key_prefix` vector scoping, temporal (`as_of`), `negative_similarity`, `include_partial`, `ids_only`, and enriched match provenance (`content_hash`, `content_kind`, `media_ref`, `excerpt`)
- `POST /v1/search/parse` — parse a natural-language query into a recursive boolean `QueryAST`
- `GET /v1/events?after=<seq>&limit=<n>` — stateless cursor-based HTTP event stream (consumers manage their own cursors)
- `GET /v1/jobs`, `GET /v1/jobs/{id}` — inspect `extraction_jobs` queue with filters (`status`, `job_kind`, `document_id`, `profile_name`, `limit`, `offset`) and status counts
- `POST /v1/jobs/{id}/retry`, `POST /v1/jobs/retry` — retry `failed` or `cancelled` jobs (single or filtered bulk)
- `POST /v1/jobs/{id}/cancel`, `POST /v1/jobs/cancel` — cancel `pending` jobs (single or filtered bulk)
- `GET /v1/batches`, `GET /v1/batches/{id}` — inspect `extraction_batches` and their items (`?include_requests=true`)

## Docker Deployment

```sh
cp .env.example .env  # configure POSTGRES_PASSWORD, API_KEY, LLM_*, EMBEDDING_*
make up               # build and start PostgreSQL + knowledge (runs embedded migrations on startup)
make down             # stop containers while preserving volumes
```

The `knowledge` binary embeds all SQL migrations (`goose` with a PostgreSQL advisory lock) and supports:
- `knowledge migrate` — apply pending migrations and exit (`AUTO_MIGRATE=true` runs them automatically on startup in Docker Compose)
- `knowledge healthcheck` — probe `GET /healthz` for container healthchecks
- `KNOWLEDGE_ROLE=all|api|worker|search` (or `-role`) — run as a single container (`all`, default), API-only (`api`), background workers only (`worker`, exposing only `/healthz` and `/metrics` unless `HTTP_ADDR=disabled`), or a stateless read-only search node (`search`, exposing only `/v1/search`, `/v1/search/parse`, `/healthz`, and `/metrics`)
- `SEARCH_PARSER_ENABLED`, `SEARCH_LLM_MODEL` & `EMBEDDING_VECTOR_SPACE` — optional search-node toggles to disable server-side LLM query parsing (gracefully falling back to single-leaf or client-hint queries), override the search parser model, and enforce embedding vector-space compatibility
- `API_KEY` / `API_KEYS` and `READONLY_API_KEY` / `READONLY_API_KEYS` — optional Bearer token authentication for `/v1/*` and `/metrics` (`/healthz` stays open; empty disables auth for local dev). Read-only keys permit `GET`/`HEAD` and read-only `POST` endpoints (`/v1/search`, `/v1/search/parse`, `/v1/documents/batch`) while rejecting writes with `403 Forbidden`.
- Embeddable Go search core (`backend/pkg/searchcore`) — exposes `Engine` (in-process PostgreSQL/pgvector search), `HTTPClient` (remote `search` node client), `Projector` (unidirectional pull replicator with `MigrateUp` and `OnDocumentSynced`), and `Percolator` (in-memory saved-search reverse matcher) behind a single domain-agnostic package.

## Local Setup

Requires Docker Compose and Go 1.27.1.

```sh
make infra-config  # validate Compose configuration
make infra         # start PostgreSQL (pgvector)
make migrate       # apply embedded database migrations
make run           # start the knowledge HTTP API
make test          # run unit and integration tests
make infra-stop    # stop containers while preserving volumes
```

The `knowledge` Compose project uses isolated volumes and binds only to localhost. PostgreSQL listens on `127.0.0.1:55433` and the HTTP API defaults to `127.0.0.1:8080`. See [.env.example](.env.example) for local settings. If you change the database port via `.env`, export the updated `DATABASE_URL` before running `make migrate`.

The Go module and `sqlc` configuration live in `backend/`. Run `make sqlc` after modifying queries under `backend/db/queries/`.

```sh
make ccc-index
make ccc-doctor
```
