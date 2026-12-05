-- name: InsertKnowledgeEvent :one
INSERT INTO knowledge_events (event_type, document_id, revision_id, payload)
VALUES ($1, $2, $3, $4)
RETURNING seq, event_type, document_id, revision_id, payload, created_at;

-- name: ListKnowledgeEvents :many
SELECT seq, event_type, document_id, revision_id, payload, created_at
FROM knowledge_events
WHERE seq > $1
  AND txid < pg_snapshot_xmin(pg_current_snapshot())
  AND (sqlc.narg('event_type')::text IS NULL OR event_type = sqlc.narg('event_type')::text)
  AND (sqlc.narg('document_id')::text IS NULL OR document_id = sqlc.narg('document_id')::text)
ORDER BY seq ASC
LIMIT $2;

-- name: GetVisibleEventWatermark :one
SELECT COALESCE(MAX(seq), 0)::bigint AS watermark
FROM knowledge_events
WHERE txid < pg_snapshot_xmin(pg_current_snapshot());
