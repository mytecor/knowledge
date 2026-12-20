-- name: ClaimBatchCandidateJobs :many
-- Select a bounded newest-first share. Fill all remaining slots in ready order,
-- including when there are too few recent jobs. Lock jobs only, never documents.
WITH recent AS (
    SELECT ej.id
    FROM extraction_jobs ej
    JOIN documents d ON d.id = ej.document_id
    WHERE ej.status = 'pending'
      AND ej.next_run_at <= now()
      AND ej.attempts < ej.max_attempts
      AND ej.job_kind = 'extract_facts'
      AND ej.profile_name = $1
      AND ej.profile_version = $2
      AND d.deleted_at IS NULL
    ORDER BY d.created_at DESC, d.id, ej.next_run_at, ej.id
    LIMIT sqlc.arg(recent_limit)::int
    FOR UPDATE OF ej SKIP LOCKED
), oldest AS (
    SELECT ej.id
    FROM extraction_jobs ej
    WHERE ej.status = 'pending'
      AND ej.next_run_at <= now()
      AND ej.attempts < ej.max_attempts
      AND ej.job_kind = 'extract_facts'
      AND ej.profile_name = $1
      AND ej.profile_version = $2
      AND NOT EXISTS (SELECT 1 FROM recent r WHERE r.id = ej.id)
    ORDER BY ej.next_run_at, ej.id
    LIMIT (sqlc.arg(batch_size)::int - (SELECT count(*) FROM recent))
    FOR UPDATE OF ej SKIP LOCKED
), candidates AS (
    SELECT id FROM recent UNION ALL SELECT id FROM oldest
)
UPDATE extraction_jobs j
SET status = 'batched',
    attempts = j.attempts + 1,
    batch_id = $3,
    locked_until = NULL,
    updated_at = now()
FROM candidates
WHERE j.id = candidates.id
RETURNING j.id, j.job_kind, j.content_hash, j.document_id, j.revision_id,
          j.profile_name, j.profile_version, j.attempts, j.max_attempts;

-- name: CreateExtractionBatch :one
INSERT INTO extraction_batches (profile_name, profile_version, model, status)
VALUES ($1, $2, $3, 'collecting')
RETURNING id, provider_batch_id, input_file_id, output_file_id, profile_name, profile_version,
          model, status, last_error, created_at, updated_at, imported_at;

-- name: InsertExtractionBatchItem :exec
INSERT INTO extraction_batch_items (batch_id, custom_id, job_id, content_hash, document_id, revision_id, request_body)
VALUES ($1, $2, $3, $4, $5, $6, $7);

-- name: UpdateExtractionBatchPrepared :execrows
UPDATE extraction_batches
SET provider_batch_id = $2,
    model = $3,
    status = 'prepared',
    last_error = NULL,
    updated_at = now()
WHERE id = $1 AND status = 'collecting';

-- name: UpdateExtractionBatchUploaded :exec
UPDATE extraction_batches
SET input_file_id = $2,
    status = 'uploaded',
    last_error = NULL,
    updated_at = now()
WHERE id = $1;

-- name: UpdateExtractionBatchSubmitted :exec
UPDATE extraction_batches
SET provider_batch_id = COALESCE($2, provider_batch_id),
    status = $3,
    last_error = NULL,
    updated_at = now()
WHERE id = $1;

-- name: UpdateExtractionBatchStatus :exec
UPDATE extraction_batches
SET status = $2,
    output_file_id = COALESCE(NULLIF($3, ''), output_file_id),
    last_error = $4,
    updated_at = now()
WHERE id = $1;

-- name: MarkExtractionBatchImported :exec
UPDATE extraction_batches
SET status = $2,
    output_file_id = COALESCE(NULLIF($3, ''), output_file_id),
    last_error = $4,
    updated_at = now(),
    imported_at = now()
WHERE id = $1;

-- name: ListOpenExtractionBatches :many
SELECT id, provider_batch_id, input_file_id, output_file_id, profile_name, profile_version,
       model, status, last_error, created_at, updated_at, imported_at
FROM extraction_batches
WHERE imported_at IS NULL
ORDER BY created_at ASC, id ASC
LIMIT $1;

-- name: ListExtractionBatchItems :many
SELECT batch_id, custom_id, job_id, content_hash, document_id, revision_id,
       request_body, status, last_error, representative_id, reused_hash
FROM extraction_batch_items
WHERE batch_id = $1
ORDER BY custom_id::int ASC;

-- name: UpdateExtractionBatchItemStatus :exec
UPDATE extraction_batch_items
SET status = $3,
    last_error = $4
WHERE batch_id = $1 AND custom_id = $2;

-- name: ListDistinctPendingBatchProfiles :many
SELECT DISTINCT profile_name, profile_version
FROM extraction_jobs
WHERE status = 'pending'
  AND next_run_at <= now()
  AND attempts < max_attempts
  AND job_kind = 'extract_facts'
ORDER BY profile_name, profile_version;

-- name: ListPendingBatchProfileStats :many
SELECT ej.profile_name,
       ej.profile_version,
       COUNT(*)::int AS pending_count,
       MIN(ej.created_at)::timestamptz AS oldest_created_at
FROM extraction_jobs ej
LEFT JOIN extraction_profiles p
  ON p.name = ej.profile_name AND p.version = ej.profile_version
WHERE ej.status = 'pending'
  AND ej.next_run_at <= now()
  AND ej.attempts < ej.max_attempts
  AND ej.job_kind = 'extract_facts'
  AND COALESCE(LOWER(p.config->>'execution_mode'), '') <> 'sync'
  AND (NOT sqlc.arg('only_explicit_batch')::bool OR COALESCE(LOWER(p.config->>'execution_mode'), '') = 'batch')
GROUP BY ej.profile_name, ej.profile_version
ORDER BY ej.profile_name, ej.profile_version;

-- name: CountOpenExtractionBatches :one
SELECT COUNT(*)::int AS count
FROM extraction_batches
WHERE imported_at IS NULL
  AND status NOT IN ('failed', 'expired', 'cancelled', 'imported');

-- name: ListExtractionBatches :many
SELECT b.id, b.provider_batch_id, b.input_file_id, b.output_file_id,
       b.profile_name, b.profile_version, b.model, b.status, b.last_error,
       b.created_at, b.updated_at, b.imported_at,
       (SELECT COUNT(*) FROM extraction_batch_items bi WHERE bi.batch_id = b.id)::bigint AS item_count
FROM extraction_batches b
WHERE (sqlc.narg('status')::text IS NULL OR b.status = sqlc.narg('status')::text)
  AND (sqlc.narg('profile_name')::text IS NULL OR b.profile_name = sqlc.narg('profile_name')::text)
ORDER BY b.id DESC
LIMIT sqlc.arg('limit_rows')::int
OFFSET sqlc.arg('offset_rows')::int;

-- name: CountExtractionBatchesByStatus :many
SELECT status, COUNT(*)::bigint AS count
FROM extraction_batches
WHERE (sqlc.narg('profile_name')::text IS NULL OR profile_name = sqlc.narg('profile_name')::text)
GROUP BY status;

-- name: GetExtractionBatch :one
SELECT id, provider_batch_id, input_file_id, output_file_id,
       profile_name, profile_version, model, status, last_error,
       created_at, updated_at, imported_at
FROM extraction_batches
WHERE id = $1;

-- name: CountExtractionBatchItemsByStatus :many
SELECT status, COUNT(*)::bigint AS count
FROM extraction_batch_items
WHERE batch_id = $1
GROUP BY status;

-- name: RetryFailedBatchJobs :execrows
WITH retried AS (
    UPDATE extraction_jobs
    SET status = CASE WHEN attempts < max_attempts THEN 'pending' ELSE 'failed' END,
        locked_until = NULL,
        next_run_at = now() + make_interval(secs => sqlc.arg('delay_seconds')::double precision),
        last_error = sqlc.arg('reason')::text,
        updated_at = now()
    WHERE batch_id = sqlc.arg('id')::bigint AND status = 'batched'
    RETURNING id
)
UPDATE extraction_batch_items
SET status = 'failed', last_error = sqlc.arg('reason')::text
WHERE batch_id = sqlc.arg('id')::bigint AND job_id IN (SELECT id FROM retried);

-- name: BatchImageInputs :many
SELECT bi.custom_id, bi.content_hash, bi.revision_id, c.media_ref, c.mime_type, ec.embedding
FROM extraction_batch_items bi
JOIN contents c ON c.content_hash = bi.content_hash
LEFT JOIN image_embedding_cache ec
  ON ec.content_hash = bi.content_hash AND ec.model = sqlc.arg(model)
WHERE bi.batch_id = sqlc.arg(batch_id)
  AND bi.revision_id IS NOT NULL AND c.kind = 'image'
ORDER BY bi.job_id;

-- name: CacheImageEmbedding :exec
INSERT INTO image_embedding_cache(content_hash, model, embedding)
VALUES ($1, $2, $3) ON CONFLICT DO NOTHING;

-- name: SetBatchImageRepresentative :exec
UPDATE extraction_batch_items SET representative_id = $3, reused_hash = $4
WHERE batch_id = $1 AND custom_id = $2;

-- name: NearestExtractedImages :many
-- Only direct, successful extractions from this exact profile are reusable.
-- Exclude aliases to prevent similarity drift over successive batches.
SELECT bi.custom_id, nearest.content_hash, c.media_ref
FROM extraction_batch_items bi
JOIN image_embedding_cache src ON src.content_hash = bi.content_hash AND src.model = sqlc.arg(model)
JOIN LATERAL (
    SELECT n.content_hash
    FROM (
        SELECT dst.content_hash, (dst.embedding::vector(768) <=> src.embedding::vector(768)) AS distance
        FROM image_embedding_cache dst
        WHERE dst.model = src.model AND dst.content_hash <> src.content_hash
        ORDER BY dst.embedding::vector(768) <=> src.embedding::vector(768)
        LIMIT 8
    ) n
    JOIN content_extractions e ON e.content_hash = n.content_hash
    WHERE n.distance <= 1 - sqlc.arg(threshold)::float8
      AND e.profile_name = sqlc.arg(profile_name) AND e.profile_version = sqlc.arg(profile_version)
      AND e.fact_count > 0
      AND NOT EXISTS (
          SELECT 1 FROM extraction_batch_items a
          WHERE a.content_hash = n.content_hash AND (a.representative_id IS NOT NULL OR a.reused_hash IS NOT NULL)
      )
    ORDER BY n.distance, n.content_hash LIMIT 1
) nearest ON true
JOIN contents c ON c.content_hash = nearest.content_hash AND c.kind = 'image'
WHERE bi.batch_id = sqlc.arg(batch_id);
