-- name: InsertDocumentIfNotExists :exec
INSERT INTO documents (id, source)
VALUES ($1, $2)
ON CONFLICT (id) DO NOTHING;

-- name: UpsertDocument :one
INSERT INTO documents (id, source, deleted_at, updated_at)
VALUES ($1, $2, NULL, now())
ON CONFLICT (id) DO UPDATE
SET source = CASE WHEN EXCLUDED.source <> '' THEN EXCLUDED.source ELSE documents.source END,
    deleted_at = NULL,
    updated_at = now()
RETURNING id, source, current_revision_id, deleted_at, created_at, updated_at;

-- name: GetDocument :one
SELECT id, source, current_revision_id, deleted_at, created_at, updated_at
FROM documents
WHERE id = $1;

-- name: GetDocumentForUpdate :one
SELECT id, source, current_revision_id, deleted_at, created_at, updated_at
FROM documents
WHERE id = $1
FOR UPDATE;

-- name: SetDocumentCurrentRevision :exec
UPDATE documents
SET current_revision_id = $2,
    source = CASE WHEN sqlc.arg('source')::text <> '' THEN sqlc.arg('source')::text ELSE source END,
    deleted_at = NULL,
    updated_at = now()
WHERE id = $1;

-- name: MarkDocumentDeleted :one
UPDATE documents
SET deleted_at = now(),
    updated_at = now()
WHERE id = $1
RETURNING id, source, current_revision_id, deleted_at, created_at, updated_at;

-- name: GetRevisionBySourceRevision :one
SELECT id, document_id, revision_number, source_revision, source_sequence, source_updated_at, raw_payload, received_at
FROM document_revisions
WHERE document_id = $1 AND source_revision = $2;

-- name: GetRevisionByID :one
SELECT id, document_id, revision_number, source_revision, source_sequence, source_updated_at, raw_payload, received_at
FROM document_revisions
WHERE id = $1;

-- name: NextRevisionNumber :one
SELECT COALESCE(MAX(revision_number), 0)::int + 1 AS next_revision_number
FROM document_revisions
WHERE document_id = $1;

-- name: InsertRevision :one
INSERT INTO document_revisions (document_id, revision_number, source_revision, source_sequence, source_updated_at, raw_payload)
VALUES ($1, $2, $3, $4, $5, $6)
RETURNING id, document_id, revision_number, source_revision, source_sequence, source_updated_at, raw_payload, received_at;

-- name: ListDocumentRevisions :many
SELECT id, document_id, revision_number, source_revision, source_sequence, source_updated_at, raw_payload, received_at
FROM document_revisions
WHERE document_id = $1
ORDER BY revision_number DESC;

-- name: UpsertContent :one
INSERT INTO contents (content_hash, kind, mime_type, media_ref, text_body, json_body, metadata)
VALUES ($1, $2, $3, $4, $5, $6, $7)
ON CONFLICT (content_hash) DO UPDATE
SET mime_type = CASE WHEN contents.mime_type = '' THEN EXCLUDED.mime_type ELSE contents.mime_type END,
    media_ref = COALESCE(NULLIF(EXCLUDED.media_ref, ''), contents.media_ref)
RETURNING content_hash, kind, mime_type, media_ref, text_body, json_body, metadata, created_at;

-- name: GetContent :one
SELECT content_hash, kind, mime_type, media_ref, text_body, json_body, metadata, created_at
FROM contents
WHERE content_hash = $1;

-- name: InsertRevisionContent :exec
INSERT INTO revision_contents (revision_id, content_hash, role, position)
VALUES ($1, $2, $3, $4)
ON CONFLICT (revision_id, content_hash, role, position) DO NOTHING;

-- name: ListRevisionContentHashes :many
SELECT DISTINCT content_hash
FROM revision_contents
WHERE revision_id = $1
ORDER BY content_hash;

-- name: ListRevisionContents :many
SELECT rc.content_hash, rc.role, rc.position,
       c.kind, c.mime_type, c.media_ref, c.text_body, c.json_body, c.metadata
FROM revision_contents rc
JOIN contents c ON c.content_hash = rc.content_hash
WHERE rc.revision_id = $1
ORDER BY rc.role, rc.position, rc.content_hash;

-- name: IsContentInCurrentRevision :one
SELECT EXISTS (
    SELECT 1
    FROM documents d
    JOIN revision_contents rc ON rc.revision_id = d.current_revision_id
    WHERE d.id = $1
      AND d.deleted_at IS NULL
      AND rc.content_hash = $2
) AS is_current;

-- name: FindDocumentsByContentHash :many
SELECT DISTINCT d.id AS document_id, d.source, d.current_revision_id
FROM documents d
JOIN revision_contents rc ON rc.revision_id = d.current_revision_id
WHERE d.deleted_at IS NULL
  AND rc.content_hash = $1
ORDER BY d.id;

-- name: FindDocumentContentTargetsByHash :many
SELECT DISTINCT d.id AS document_id, d.source, d.current_revision_id, rc.role, c.mime_type
FROM documents d
JOIN revision_contents rc ON rc.revision_id = d.current_revision_id
JOIN contents c ON c.content_hash = rc.content_hash
WHERE d.deleted_at IS NULL
  AND rc.content_hash = $1
ORDER BY d.id, rc.role;

-- name: ListDocumentsByIDs :many
SELECT id, source, current_revision_id, deleted_at, created_at, updated_at
FROM documents
WHERE id = ANY($1::text[]);

-- name: ListRevisionContentsByRevisionIDs :many
SELECT rc.revision_id, rc.content_hash, rc.role, rc.position,
       c.kind, c.mime_type, c.media_ref, c.text_body, c.json_body, c.metadata
FROM revision_contents rc
JOIN contents c ON c.content_hash = rc.content_hash
WHERE rc.revision_id = ANY($1::bigint[])
ORDER BY rc.revision_id, rc.role, rc.position, rc.content_hash;

-- name: ListDocumentsCursor :many
SELECT id, source, current_revision_id, deleted_at, created_at, updated_at
FROM documents
WHERE (sqlc.arg('include_deleted')::bool OR deleted_at IS NULL)
  AND (sqlc.narg('sources')::text[] IS NULL OR source = ANY(sqlc.narg('sources')::text[]))
  AND (sqlc.arg('after_id')::text = '' OR id > sqlc.arg('after_id')::text)
ORDER BY id ASC
LIMIT sqlc.arg('limit_rows')::int;
