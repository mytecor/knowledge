-- name: EnqueueExtractionJob :exec
INSERT INTO extraction_jobs (job_kind, content_hash, document_id, revision_id, profile_name, profile_version, dedupe_key)
VALUES ($1, $2, $3, $4, $5, $6, $7)
ON CONFLICT (dedupe_key) WHERE status IN ('pending', 'running', 'batched') DO NOTHING;

-- name: ClaimNextExtractionJob :one
WITH next_job AS (
    SELECT id
    FROM extraction_jobs
    WHERE (
        (status = 'pending' AND next_run_at <= now())
        OR (status = 'running' AND locked_until IS NOT NULL AND locked_until <= now())
    )
      AND attempts < max_attempts
    ORDER BY next_run_at ASC, id ASC
    FOR UPDATE SKIP LOCKED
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
