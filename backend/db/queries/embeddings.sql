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
       (1.0 - (e.embedding <=> sqlc.arg(query_vector)::text::vector))::float8 AS similarity
FROM embeddings e
JOIN document_facts df ON df.id = e.document_fact_id
JOIN documents d ON d.id = e.document_id
WHERE e.target_kind = 'fact'
  AND e.model = sqlc.arg(model)
  AND e.dims = sqlc.arg(dims)
  AND d.deleted_at IS NULL
  AND (sqlc.arg(source)::text = '' OR d.source = sqlc.arg(source)::text)
  AND df.valid_to IS NULL
  AND (1.0 - (e.embedding <=> sqlc.arg(query_vector)::text::vector)) >= sqlc.arg(min_similarity)::float8
ORDER BY e.embedding <=> sqlc.arg(query_vector)::text::vector
LIMIT sqlc.arg(row_limit);

-- name: SearchFactEmbeddings768 :many
SELECT e.document_id,
       e.document_fact_id,
       df.fact_key,
       df.polarity,
       df.value_text,
       (1.0 - (e.embedding::vector(768) <=> sqlc.arg(query_vector)::text::vector(768)))::float8 AS similarity
FROM embeddings e
JOIN document_facts df ON df.id = e.document_fact_id
JOIN documents d ON d.id = e.document_id
WHERE e.target_kind = 'fact'
  AND e.model = sqlc.arg(model)
  AND e.dims = 768
  AND d.deleted_at IS NULL
  AND (sqlc.arg(source)::text = '' OR d.source = sqlc.arg(source)::text)
  AND df.valid_to IS NULL
  AND (1.0 - (e.embedding::vector(768) <=> sqlc.arg(query_vector)::text::vector(768))) >= sqlc.arg(min_similarity)::float8
ORDER BY e.embedding::vector(768) <=> sqlc.arg(query_vector)::text::vector(768)
LIMIT sqlc.arg(row_limit);

-- name: SearchContentEmbeddings :many
SELECT DISTINCT ON (d.id)
       d.id AS document_id,
       e.content_hash,
       (1.0 - (e.embedding <=> sqlc.arg(query_vector)::text::vector))::float8 AS similarity
FROM embeddings e
JOIN revision_contents rc ON rc.content_hash = e.content_hash
JOIN documents d ON d.current_revision_id = rc.revision_id
WHERE e.target_kind = sqlc.arg(target_kind)
  AND e.model = sqlc.arg(model)
  AND e.dims = sqlc.arg(dims)
  AND d.deleted_at IS NULL
  AND (sqlc.arg(source)::text = '' OR d.source = sqlc.arg(source)::text)
  AND (1.0 - (e.embedding <=> sqlc.arg(query_vector)::text::vector)) >= sqlc.arg(min_similarity)::float8
ORDER BY d.id, e.embedding <=> sqlc.arg(query_vector)::text::vector
LIMIT sqlc.arg(row_limit);

-- name: SearchFactEmbeddingsForDocuments :many
SELECT e.document_id,
       e.document_fact_id,
       df.fact_key,
       df.polarity,
       df.value_text,
       (1.0 - (e.embedding <=> sqlc.arg(query_vector)::text::vector))::float8 AS similarity
FROM embeddings e
JOIN document_facts df ON df.id = e.document_fact_id
JOIN documents d ON d.id = e.document_id
WHERE e.target_kind = 'fact'
  AND e.model = sqlc.arg(model)
  AND e.dims = sqlc.arg(dims)
  AND e.document_id = ANY(sqlc.arg(document_ids)::text[])
  AND d.deleted_at IS NULL
  AND (sqlc.arg(source)::text = '' OR d.source = sqlc.arg(source)::text)
  AND df.valid_to IS NULL
  AND (1.0 - (e.embedding <=> sqlc.arg(query_vector)::text::vector)) >= sqlc.arg(min_similarity)::float8;

-- name: SearchContentEmbeddingsForDocuments :many
SELECT DISTINCT ON (d.id)
       d.id AS document_id,
       e.content_hash,
       (1.0 - (e.embedding <=> sqlc.arg(query_vector)::text::vector))::float8 AS similarity
FROM embeddings e
JOIN revision_contents rc ON rc.content_hash = e.content_hash
JOIN documents d ON d.current_revision_id = rc.revision_id
WHERE e.target_kind = sqlc.arg(target_kind)
  AND e.model = sqlc.arg(model)
  AND e.dims = sqlc.arg(dims)
  AND d.id = ANY(sqlc.arg(document_ids)::text[])
  AND d.deleted_at IS NULL
  AND (sqlc.arg(source)::text = '' OR d.source = sqlc.arg(source)::text)
  AND (1.0 - (e.embedding <=> sqlc.arg(query_vector)::text::vector)) >= sqlc.arg(min_similarity)::float8
ORDER BY d.id, e.embedding <=> sqlc.arg(query_vector)::text::vector;

-- name: GetQueryEmbeddingCache :one
SELECT embedding::text AS vector_text
FROM query_embedding_cache
WHERE model = $1
  AND dims = $2
  AND task_type = $3
  AND query_text = $4;

-- name: UpsertQueryEmbeddingCache :exec
INSERT INTO query_embedding_cache (model, dims, task_type, query_text, embedding)
VALUES ($1, $2, $3, $4, $5::text::vector)
ON CONFLICT (model, dims, task_type, query_text) DO UPDATE
SET embedding = EXCLUDED.embedding,
    created_at = now();
