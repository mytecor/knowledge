-- name: UpsertFactEmbedding :one
INSERT INTO embeddings (target_kind, document_id, document_fact_id, content_hash, model, dims, embedding)
VALUES ('fact', $1, $2, $3, $4, $5, $6::text::vector)
ON CONFLICT (document_fact_id, model) WHERE document_fact_id IS NOT NULL DO UPDATE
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
  AND (sqlc.narg(sources)::text[] IS NULL OR d.source = ANY(sqlc.narg(sources)::text[]))
  AND (sqlc.narg(fact_keys)::text[] IS NULL OR df.fact_key = ANY(sqlc.narg(fact_keys)::text[]))
  AND (sqlc.arg(fact_key_prefix)::text = '' OR df.fact_key LIKE sqlc.arg(fact_key_prefix)::text || '%')
  AND (
      (sqlc.narg(as_of)::timestamptz IS NULL AND d.deleted_at IS NULL AND df.valid_to IS NULL)
      OR (sqlc.narg(as_of)::timestamptz IS NOT NULL AND df.valid_from <= sqlc.narg(as_of)::timestamptz AND (df.valid_to IS NULL OR df.valid_to > sqlc.narg(as_of)::timestamptz))
  )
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
  AND (sqlc.narg(sources)::text[] IS NULL OR d.source = ANY(sqlc.narg(sources)::text[]))
  AND (sqlc.narg(fact_keys)::text[] IS NULL OR df.fact_key = ANY(sqlc.narg(fact_keys)::text[]))
  AND (sqlc.arg(fact_key_prefix)::text = '' OR df.fact_key LIKE sqlc.arg(fact_key_prefix)::text || '%')
  AND (
      (sqlc.narg(as_of)::timestamptz IS NULL AND d.deleted_at IS NULL AND df.valid_to IS NULL)
      OR (sqlc.narg(as_of)::timestamptz IS NOT NULL AND df.valid_from <= sqlc.narg(as_of)::timestamptz AND (df.valid_to IS NULL OR df.valid_to > sqlc.narg(as_of)::timestamptz))
  )
  AND (1.0 - (e.embedding::vector(768) <=> sqlc.arg(query_vector)::text::vector(768))) >= sqlc.arg(min_similarity)::float8
ORDER BY e.embedding::vector(768) <=> sqlc.arg(query_vector)::text::vector(768)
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
  AND (sqlc.narg(sources)::text[] IS NULL OR d.source = ANY(sqlc.narg(sources)::text[]))
  AND (sqlc.narg(fact_keys)::text[] IS NULL OR df.fact_key = ANY(sqlc.narg(fact_keys)::text[]))
  AND (sqlc.arg(fact_key_prefix)::text = '' OR df.fact_key LIKE sqlc.arg(fact_key_prefix)::text || '%')
  AND (
      (sqlc.narg(as_of)::timestamptz IS NULL AND d.deleted_at IS NULL AND df.valid_to IS NULL)
      OR (sqlc.narg(as_of)::timestamptz IS NOT NULL AND df.valid_from <= sqlc.narg(as_of)::timestamptz AND (df.valid_to IS NULL OR df.valid_to > sqlc.narg(as_of)::timestamptz))
  )
  AND (1.0 - (e.embedding <=> sqlc.arg(query_vector)::text::vector)) >= sqlc.arg(min_similarity)::float8;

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

-- name: GetQueryParserCache :one
SELECT ast_json
FROM query_parser_cache
WHERE cache_key = $1;

-- name: UpsertQueryParserCache :exec
INSERT INTO query_parser_cache (cache_key, query_text, ast_json)
VALUES ($1, $2, $3)
ON CONFLICT (cache_key) DO UPDATE
SET query_text = EXCLUDED.query_text,
    ast_json = EXCLUDED.ast_json,
    created_at = now();

-- name: GetFactEmbeddingCacheBatch :many
SELECT text_hash, embedding::text AS vector_text
FROM fact_embedding_cache
WHERE model = $1
  AND dims = $2
  AND text_hash = ANY($3::text[]);

-- name: UpsertFactEmbeddingCache :exec
INSERT INTO fact_embedding_cache (model, dims, text_hash, embedding)
VALUES ($1, $2, $3, $4::text::vector)
ON CONFLICT (model, dims, text_hash) DO UPDATE
SET embedding = EXCLUDED.embedding,
    created_at = now();
