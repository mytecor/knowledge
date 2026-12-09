-- name: EnqueueExtractionJob :exec
INSERT INTO extraction_jobs (job_kind, content_hash, document_id, revision_id, profile_name, profile_version, dedupe_key)
VALUES ($1, $2, $3, $4, $5, $6, $7)
ON CONFLICT (dedupe_key) WHERE status IN ('pending', 'running', 'batched') DO NOTHING;

-- name: ClaimNextExtractionJob :one
WITH pending_candidates AS (
    SELECT j.id, j.next_run_at
    FROM extraction_jobs j
    LEFT JOIN extraction_profiles p
      ON p.name = j.profile_name AND p.version = j.profile_version
    WHERE j.job_kind = 'extract_facts'
      AND j.status = 'pending'
      AND j.next_run_at <= now()
      AND j.attempts < j.max_attempts
      AND COALESCE(LOWER(p.config->>'execution_mode'), '') <> 'batch'
    ORDER BY j.next_run_at ASC, j.id ASC
    FOR UPDATE OF j SKIP LOCKED
    LIMIT 1
),
expired_candidates AS (
    SELECT j.id, j.next_run_at
    FROM extraction_jobs j
    LEFT JOIN extraction_profiles p
      ON p.name = j.profile_name AND p.version = j.profile_version
    WHERE j.job_kind = 'extract_facts'
      AND j.status = 'running'
      AND j.locked_until IS NOT NULL
      AND j.locked_until <= now()
      AND j.attempts < j.max_attempts
      AND COALESCE(LOWER(p.config->>'execution_mode'), '') <> 'batch'
    ORDER BY j.locked_until ASC, j.id ASC
    FOR UPDATE OF j SKIP LOCKED
    LIMIT 1
),
next_job AS (
    SELECT id
    FROM (
        SELECT id, next_run_at FROM pending_candidates
        UNION ALL
        SELECT id, next_run_at FROM expired_candidates
    ) combined
    ORDER BY next_run_at ASC, id ASC
    LIMIT 1
)
UPDATE extraction_jobs j
SET status = 'running',
    attempts = j.attempts + 1,
    locked_until = now() + make_interval(secs => sqlc.arg('lease_seconds')::double precision),
    updated_at = now()
FROM next_job
WHERE j.id = next_job.id
RETURNING j.id, j.job_kind, j.content_hash, j.document_id, j.revision_id,
          j.profile_name, j.profile_version, j.status, j.attempts, j.max_attempts,
          j.last_error, j.dedupe_key, j.next_run_at, j.locked_until, j.created_at, j.updated_at;

-- name: FailExhaustedExpiredJobs :execrows
UPDATE extraction_jobs
SET status = 'failed',
    locked_until = NULL,
    last_error = COALESCE(last_error, 'worker lease expired after max attempts'),
    updated_at = now()
WHERE status = 'running'
  AND locked_until IS NOT NULL
  AND locked_until <= now()
  AND attempts >= max_attempts;

-- name: CompleteExtractionJob :exec
UPDATE extraction_jobs
SET status = 'completed',
    locked_until = NULL,
    last_error = NULL,
    updated_at = now()
WHERE id = $1;

-- name: CompleteExtractionJobsBatch :exec
UPDATE extraction_jobs
SET status = 'completed',
    locked_until = NULL,
    last_error = NULL,
    updated_at = now()
WHERE id = ANY(sqlc.arg('ids')::bigint[]);

-- name: CompletePendingExtractionJobsByDedupeKey :execrows
UPDATE extraction_jobs
SET status = 'completed',
    locked_until = NULL,
    last_error = NULL,
    updated_at = now()
WHERE dedupe_key = $1
  AND status = 'pending';

-- name: MarkExtractionJobStale :exec
UPDATE extraction_jobs
SET status = 'stale',
    locked_until = NULL,
    last_error = $2,
    updated_at = now()
WHERE id = $1;

-- name: RetryExtractionJob :exec
UPDATE extraction_jobs
SET status = CASE WHEN attempts < max_attempts THEN 'pending' ELSE 'failed' END,
    locked_until = NULL,
    next_run_at = CASE WHEN attempts < max_attempts THEN now() + make_interval(secs => sqlc.arg('delay_seconds')::double precision) ELSE next_run_at END,
    last_error = $2,
    updated_at = now()
WHERE id = $1;

-- name: FailExtractionJob :exec
UPDATE extraction_jobs
SET status = 'failed',
    locked_until = NULL,
    last_error = $2,
    updated_at = now()
WHERE id = $1;

-- name: ListPendingExtractionJobs :many
SELECT id, job_kind, content_hash, document_id, revision_id,
       profile_name, profile_version, status, attempts, max_attempts,
       last_error, dedupe_key, next_run_at, locked_until, created_at, updated_at
FROM extraction_jobs
WHERE status = 'pending'
ORDER BY next_run_at ASC, id ASC
LIMIT $1;

-- name: ListBackfillTargets :many
SELECT DISTINCT ON (d.id, rc.content_hash)
       d.id AS document_id,
       d.current_revision_id AS revision_id,
       rc.content_hash,
       c.kind AS content_kind
FROM documents d
JOIN revision_contents rc ON rc.revision_id = d.current_revision_id
JOIN contents c ON c.content_hash = rc.content_hash
WHERE d.deleted_at IS NULL
  AND d.current_revision_id IS NOT NULL
  AND (sqlc.arg('content_kind')::text = 'any' OR c.kind = sqlc.arg('content_kind')::text)
  AND (sqlc.narg('source')::text IS NULL OR d.source = sqlc.narg('source')::text)
  AND (sqlc.narg('profile_sources')::text[] IS NULL OR d.source = ANY(sqlc.narg('profile_sources')::text[]))
  AND (sqlc.narg('profile_roles')::text[] IS NULL OR rc.role = ANY(sqlc.narg('profile_roles')::text[]))
  AND (sqlc.narg('profile_mime_types')::text[] IS NULL OR c.mime_type = ANY(sqlc.narg('profile_mime_types')::text[]))
  AND (sqlc.narg('document_ids')::text[] IS NULL OR d.id = ANY(sqlc.narg('document_ids')::text[]))
  AND (
      NOT sqlc.arg('only_missing')::bool
      OR (
          NOT EXISTS (
              SELECT 1
              FROM fact_evidences fe
              WHERE fe.document_id = d.id
                AND fe.content_hash = rc.content_hash
                AND fe.profile_name = sqlc.arg('profile_name')::text
                AND fe.profile_version = sqlc.arg('profile_version')::int
                AND fe.active = true
          )
          AND NOT EXISTS (
              SELECT 1
              FROM content_extractions ce
              WHERE ce.content_hash = rc.content_hash
                AND ce.profile_name = sqlc.arg('profile_name')::text
                AND ce.profile_version = sqlc.arg('profile_version')::int
                AND ce.fact_count = 0
          )
      )
  )
ORDER BY d.id, rc.content_hash
LIMIT sqlc.arg('limit_rows')::int;

-- name: EnqueueFactEmbeddingJob :exec
INSERT INTO extraction_jobs (
    job_kind, document_fact_id, content_hash, document_id, revision_id,
    profile_name, profile_version, dedupe_key
)
SELECT 'embed_fact',
       sqlc.arg('document_fact_id')::bigint,
       sqlc.narg('content_hash')::text,
       sqlc.arg('document_id')::text,
       sqlc.narg('revision_id')::bigint,
       sqlc.arg('model')::text,
       sqlc.arg('dims')::int,
       sqlc.arg('dedupe_key')::text
WHERE NOT EXISTS (
    SELECT 1
    FROM embeddings e
    WHERE e.document_fact_id = sqlc.arg('document_fact_id')::bigint
      AND e.model = sqlc.arg('model')::text
      AND e.dims = sqlc.arg('dims')::int
)
ON CONFLICT (dedupe_key) WHERE status IN ('pending', 'running', 'batched') DO NOTHING;

-- name: ClaimNextFactEmbeddingJobs :many
WITH pending_candidates AS (
    SELECT id, next_run_at
    FROM extraction_jobs
    WHERE job_kind = 'embed_fact'
      AND status = 'pending'
      AND profile_name = sqlc.arg('model')::text
      AND next_run_at <= now()
      AND attempts < max_attempts
    ORDER BY next_run_at ASC, id ASC
    FOR UPDATE SKIP LOCKED
    LIMIT sqlc.arg('limit_rows')::int
),
expired_candidates AS (
    SELECT id, next_run_at
    FROM extraction_jobs
    WHERE job_kind = 'embed_fact'
      AND status = 'running'
      AND profile_name = sqlc.arg('model')::text
      AND locked_until IS NOT NULL
      AND locked_until <= now()
      AND attempts < max_attempts
    ORDER BY locked_until ASC, id ASC
    FOR UPDATE SKIP LOCKED
    LIMIT sqlc.arg('limit_rows')::int
),
next_jobs AS (
    SELECT id
    FROM (
        SELECT id, next_run_at FROM pending_candidates
        UNION ALL
        SELECT id, next_run_at FROM expired_candidates
    ) combined
    ORDER BY next_run_at ASC, id ASC
    LIMIT sqlc.arg('limit_rows')::int
),
claimed AS (
    UPDATE extraction_jobs j
    SET status = 'running',
        attempts = j.attempts + 1,
        locked_until = now() + make_interval(secs => sqlc.arg('lease_seconds')::double precision),
        updated_at = now()
    FROM next_jobs
    WHERE j.id = next_jobs.id
    RETURNING j.id, j.document_fact_id, j.document_id, j.content_hash,
              j.profile_name, j.profile_version, j.attempts, j.max_attempts
)
SELECT c.id, c.document_fact_id, c.document_id, c.content_hash,
       c.profile_name, c.profile_version, c.attempts, c.max_attempts,
       df.fact_key, df.fact_type, df.value_text, df.valid_to, d.deleted_at
FROM claimed c
LEFT JOIN document_facts df ON df.id = c.document_fact_id
LEFT JOIN documents d ON d.id = df.document_id
ORDER BY c.id ASC;

-- name: GetMaxDocumentFactID :one
SELECT COALESCE(MAX(id), 0)::bigint AS max_id
FROM document_facts;

-- name: EnqueueIdleFactEmbeddingBackfill :one
WITH candidates AS (
    SELECT df.id AS document_fact_id,
           df.document_id
    FROM document_facts df
    JOIN documents d ON d.id = df.document_id
    WHERE df.id > sqlc.arg('after_id')::bigint
      AND d.deleted_at IS NULL
      AND df.valid_to IS NULL
      AND df.fact_type IN ('statement', 'string')
      AND df.value_text IS NOT NULL
      AND btrim(df.value_text) <> ''
      AND NOT EXISTS (
          SELECT 1
          FROM embeddings e
          WHERE e.document_fact_id = df.id
            AND e.document_fact_id > sqlc.arg('after_id')::bigint
            AND e.model = sqlc.arg('model')::text
            AND e.dims = sqlc.arg('dims')::int
      )
      AND NOT EXISTS (
          SELECT 1
          FROM extraction_jobs j
          WHERE j.job_kind = 'embed_fact'
            AND j.document_fact_id = df.id
            AND j.profile_name = sqlc.arg('model')::text
            AND j.profile_version = sqlc.arg('dims')::int
            AND j.status IN ('pending', 'running', 'failed', 'cancelled')
      )
    ORDER BY df.id ASC
    LIMIT sqlc.arg('limit_rows')::int
),
inserted AS (
    INSERT INTO extraction_jobs (
        job_kind, document_fact_id, document_id, profile_name, profile_version, dedupe_key
    )
    SELECT 'embed_fact',
           c.document_fact_id,
           c.document_id,
           sqlc.arg('model')::text,
           sqlc.arg('dims')::int,
           'embed_fact:' || c.document_fact_id::text || ':' || sqlc.arg('model')::text || ':' || sqlc.arg('dims')::text
    FROM candidates c
    ON CONFLICT (dedupe_key) WHERE status IN ('pending', 'running', 'batched') DO NOTHING
    RETURNING document_fact_id
)
SELECT COUNT(*)::bigint AS enqueued_count,
       COALESCE(MAX(document_fact_id), 0)::bigint AS max_fact_id
FROM inserted;

-- name: ListExtractionJobs :many
SELECT id, job_kind, content_hash, document_id, revision_id, document_fact_id,
       profile_name, profile_version, status, attempts, max_attempts,
       last_error, dedupe_key, batch_id, next_run_at, locked_until, created_at, updated_at
FROM extraction_jobs
WHERE (sqlc.narg('status')::text IS NULL OR status = sqlc.narg('status')::text)
  AND (sqlc.narg('job_kind')::text IS NULL OR job_kind = sqlc.narg('job_kind')::text)
  AND (sqlc.narg('document_id')::text IS NULL OR document_id = sqlc.narg('document_id')::text)
  AND (sqlc.narg('profile_name')::text IS NULL OR profile_name = sqlc.narg('profile_name')::text)
ORDER BY id DESC
LIMIT sqlc.arg('limit_rows')::int
OFFSET sqlc.arg('offset_rows')::int;

-- name: CountExtractionJobsByStatus :many
SELECT status, COUNT(*)::bigint AS count
FROM extraction_jobs
WHERE (sqlc.narg('job_kind')::text IS NULL OR job_kind = sqlc.narg('job_kind')::text)
  AND (sqlc.narg('document_id')::text IS NULL OR document_id = sqlc.narg('document_id')::text)
  AND (sqlc.narg('profile_name')::text IS NULL OR profile_name = sqlc.narg('profile_name')::text)
GROUP BY status;

-- name: CountExtractionJobsByKindAndStatus :many
SELECT job_kind, status, COUNT(*)::bigint AS count
FROM extraction_jobs
GROUP BY job_kind, status;

-- name: GetExtractionJob :one
SELECT id, job_kind, content_hash, document_id, revision_id, document_fact_id,
       profile_name, profile_version, status, attempts, max_attempts,
       last_error, dedupe_key, batch_id, next_run_at, locked_until, created_at, updated_at
FROM extraction_jobs
WHERE id = $1;

-- name: RetryExtractionJobByID :one
UPDATE extraction_jobs
SET status = 'pending',
    attempts = 0,
    last_error = NULL,
    locked_until = NULL,
    batch_id = NULL,
    next_run_at = now(),
    updated_at = now()
WHERE id = $1
  AND status IN ('failed', 'cancelled')
RETURNING id, job_kind, content_hash, document_id, revision_id, document_fact_id,
          profile_name, profile_version, status, attempts, max_attempts,
          last_error, dedupe_key, batch_id, next_run_at, locked_until, created_at, updated_at;

-- name: CancelExtractionJobByID :one
UPDATE extraction_jobs
SET status = 'cancelled',
    locked_until = NULL,
    last_error = COALESCE(NULLIF(sqlc.arg('reason')::text, ''), 'cancelled by operator'),
    updated_at = now()
WHERE id = $1
  AND status = 'pending'
RETURNING id, job_kind, content_hash, document_id, revision_id, document_fact_id,
          profile_name, profile_version, status, attempts, max_attempts,
          last_error, dedupe_key, batch_id, next_run_at, locked_until, created_at, updated_at;

-- name: BulkRetryExtractionJobs :many
WITH eligible AS (
    SELECT DISTINCT ON (j.dedupe_key) j.id
    FROM extraction_jobs j
    WHERE j.status = sqlc.arg('status')::text
      AND (sqlc.narg('job_kind')::text IS NULL OR j.job_kind = sqlc.narg('job_kind')::text)
      AND (sqlc.narg('document_id')::text IS NULL OR j.document_id = sqlc.narg('document_id')::text)
      AND (sqlc.narg('profile_name')::text IS NULL OR j.profile_name = sqlc.narg('profile_name')::text)
      AND NOT EXISTS (
          SELECT 1
          FROM extraction_jobs active
          WHERE active.dedupe_key = j.dedupe_key
            AND active.status IN ('pending', 'running', 'batched')
      )
    ORDER BY j.dedupe_key, j.id DESC
),
limited AS (
    SELECT id
    FROM eligible
    ORDER BY id DESC
    LIMIT sqlc.arg('limit_rows')::int
)
UPDATE extraction_jobs j
SET status = 'pending',
    attempts = 0,
    last_error = NULL,
    locked_until = NULL,
    batch_id = NULL,
    next_run_at = now(),
    updated_at = now()
FROM limited
WHERE j.id = limited.id
RETURNING j.id;

-- name: BulkCancelExtractionJobs :many
WITH candidates AS (
    SELECT j.id
    FROM extraction_jobs j
    WHERE j.status = 'pending'
      AND (sqlc.narg('job_kind')::text IS NULL OR j.job_kind = sqlc.narg('job_kind')::text)
      AND (sqlc.narg('document_id')::text IS NULL OR j.document_id = sqlc.narg('document_id')::text)
      AND (sqlc.narg('profile_name')::text IS NULL OR j.profile_name = sqlc.narg('profile_name')::text)
    ORDER BY j.id DESC
    FOR UPDATE SKIP LOCKED
    LIMIT sqlc.arg('limit_rows')::int
)
UPDATE extraction_jobs j
SET status = 'cancelled',
    locked_until = NULL,
    last_error = COALESCE(NULLIF(sqlc.arg('reason')::text, ''), 'cancelled by operator'),
    updated_at = now()
FROM candidates
WHERE j.id = candidates.id
RETURNING j.id;

-- name: ListLatestExtractionJobsByContentHashes :many
SELECT DISTINCT ON (content_hash, profile_name, profile_version)
       content_hash, profile_name, profile_version, status
FROM extraction_jobs
WHERE job_kind = 'extract_facts'
  AND content_hash = ANY($1::text[])
ORDER BY content_hash, profile_name, profile_version, id DESC;

-- name: ListContentExtractionsByHashes :many
SELECT content_hash, profile_name, profile_version, fact_count
FROM content_extractions
WHERE content_hash = ANY($1::text[]);

-- name: GetDocumentEmbeddingProgressByDocIDs :many
SELECT df.document_id,
       COUNT(*) FILTER (WHERE df.fact_type IN ('statement', 'string') AND df.value_text IS NOT NULL AND btrim(df.value_text) <> '')::int AS embeddable_facts,
       COUNT(*) FILTER (
           WHERE df.fact_type IN ('statement', 'string')
             AND df.value_text IS NOT NULL
             AND btrim(df.value_text) <> ''
             AND EXISTS (
                 SELECT 1 FROM embeddings e
                 WHERE e.document_fact_id = df.id
                   AND (sqlc.arg('model')::text = '' OR e.model = sqlc.arg('model')::text)
                   AND (sqlc.arg('dims')::int <= 0 OR e.dims = sqlc.arg('dims')::int)
             )
       )::int AS embedded_facts
FROM document_facts df
WHERE df.document_id = ANY(sqlc.arg('document_ids')::text[])
  AND df.valid_to IS NULL
GROUP BY df.document_id;

-- name: CountEmbeddingJobsByDocIDs :many
SELECT document_id, status, COUNT(*)::int AS count
FROM extraction_jobs
WHERE job_kind = 'embed_fact'
  AND document_id = ANY($1::text[])
GROUP BY document_id, status;
