-- name: UpsertFactEmbedding :one
INSERT INTO embeddings (target_kind, document_id, document_fact_id, content_hash, model, dims, embedding)
VALUES ('fact', $1, $2, $3, $4, $5, $6::text::vector)
ON CONFLICT (document_fact_id, model) WHERE document_fact_id IS NOT NULL DO UPDATE
SET dims = EXCLUDED.dims,
    embedding = EXCLUDED.embedding
RETURNING id, target_kind, document_id, document_fact_id, content_hash, model, dims, created_at;

-- name: UpsertContentEmbedding :one
INSERT INTO embeddings (target_kind, document_id, document_fact_id, content_hash, model, dims, embedding)
VALUES ($1, NULL, NULL, $2, $3, $4, $5::text::vector)
ON CONFLICT (target_kind, content_hash, model) WHERE content_hash IS NOT NULL AND document_fact_id IS NULL DO UPDATE
SET dims = EXCLUDED.dims,
    embedding = EXCLUDED.embedding
RETURNING id, target_kind, document_id, document_fact_id, content_hash, model, dims, created_at;

-- name: SearchFactEmbeddings :many
SELECT e.document_id,
       e.document_fact_id,
       df.fact_key,
       df.polarity,
       df.value_text,
       (1.0 - (e.embedding <=> $1::text::vector))::float8 AS similarity
FROM embeddings e
JOIN document_facts df ON df.id = e.document_fact_id
JOIN documents d ON d.id = e.document_id
WHERE e.target_kind = 'fact'
  AND e.model = $2
  AND e.dims = $3
  AND d.deleted_at IS NULL
  AND df.valid_to IS NULL
  AND (1.0 - (e.embedding <=> $1::text::vector)) >= $4::float8
ORDER BY e.embedding <=> $1::text::vector
LIMIT $5;

-- name: SearchContentEmbeddings :many
SELECT DISTINCT ON (d.id)
       d.id AS document_id,
       e.content_hash,
       (1.0 - (e.embedding <=> $1::text::vector))::float8 AS similarity
FROM embeddings e
JOIN revision_contents rc ON rc.content_hash = e.content_hash
JOIN documents d ON d.current_revision_id = rc.revision_id
WHERE e.target_kind = $2
  AND e.model = $3
  AND e.dims = $4
  AND d.deleted_at IS NULL
  AND (1.0 - (e.embedding <=> $1::text::vector)) >= $5::float8
ORDER BY d.id, e.embedding <=> $1::text::vector
LIMIT $6;
