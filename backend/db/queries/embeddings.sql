-- name: UpsertFactEmbedding :one
INSERT INTO embeddings (target_kind, document_id, document_fact_id, content_hash, model, dims, text_hash, embedding)
VALUES ('fact', $1, $2, $3, $4, $5, $6, NULL)
ON CONFLICT (document_fact_id, model) WHERE document_fact_id IS NOT NULL DO UPDATE
SET dims = EXCLUDED.dims,
    text_hash = EXCLUDED.text_hash,
    embedding = NULL
RETURNING id, target_kind, document_id, document_fact_id, content_hash, model, dims, text_hash, created_at;

-- name: SearchFactEmbeddings :many
WITH matched_texts AS MATERIALIZED (
    SELECT c.text_hash,
           (1.0 - (c.embedding <=> sqlc.arg(query_vector)::halfvec))::float8 AS similarity
    FROM fact_embedding_cache c
    WHERE c.model = sqlc.arg(model)
      AND c.dims = sqlc.arg(dims)
      AND (c.embedding <=> sqlc.arg(query_vector)::halfvec) <= (1.0 - sqlc.arg(min_similarity)::float8)
),
best_per_doc AS MATERIALIZED (
    SELECT DISTINCT ON (e.document_id, df.polarity)
           e.document_id,
           e.document_fact_id,
           df.fact_key,
           df.polarity,
           df.value_text,
           mt.similarity
    FROM matched_texts mt
    JOIN embeddings e
      ON e.target_kind = 'fact'
     AND e.model = sqlc.arg(model)
     AND e.dims = sqlc.arg(dims)
     AND e.text_hash = mt.text_hash
    JOIN document_facts df ON df.id = e.document_fact_id
    WHERE (sqlc.narg(fact_keys)::text[] IS NULL OR df.fact_key = ANY(sqlc.narg(fact_keys)::text[]))
      AND (sqlc.arg(fact_key_prefix)::text = '' OR df.fact_key LIKE sqlc.arg(fact_key_prefix)::text || '%')
      AND (
          (sqlc.narg(as_of)::timestamptz IS NULL AND df.valid_to IS NULL)
          OR (sqlc.narg(as_of)::timestamptz IS NOT NULL AND df.valid_from <= sqlc.narg(as_of)::timestamptz AND (df.valid_to IS NULL OR df.valid_to > sqlc.narg(as_of)::timestamptz))
      )
    ORDER BY e.document_id, df.polarity, mt.similarity DESC, e.document_fact_id ASC
)
SELECT b.document_id,
       b.document_fact_id,
       b.fact_key,
       b.polarity,
       b.value_text,
       b.similarity
FROM best_per_doc b
JOIN documents d ON d.id = b.document_id
WHERE (sqlc.narg(sources)::text[] IS NULL OR d.source = ANY(sqlc.narg(sources)::text[]))
  AND (sqlc.narg(as_of)::timestamptz IS NOT NULL OR d.deleted_at IS NULL);

-- name: SearchFactEmbeddings768 :many
WITH matched_texts AS MATERIALIZED (
    SELECT c.text_hash,
           (1.0 - (c.embedding::halfvec(768) <=> sqlc.arg(query_vector)::halfvec(768)))::float8 AS similarity
    FROM fact_embedding_cache c
    WHERE c.model = sqlc.arg(model)
      AND c.dims = 768
      AND (c.embedding::halfvec(768) <=> sqlc.arg(query_vector)::halfvec(768)) <= (1.0 - sqlc.arg(min_similarity)::float8)
),
best_per_doc AS MATERIALIZED (
    SELECT DISTINCT ON (e.document_id, df.polarity)
           e.document_id,
           e.document_fact_id,
           df.fact_key,
           df.polarity,
           df.value_text,
           mt.similarity
    FROM matched_texts mt
    JOIN embeddings e
      ON e.target_kind = 'fact'
     AND e.model = sqlc.arg(model)
     AND e.dims = 768
     AND e.text_hash = mt.text_hash
    JOIN document_facts df ON df.id = e.document_fact_id
    WHERE (sqlc.narg(fact_keys)::text[] IS NULL OR df.fact_key = ANY(sqlc.narg(fact_keys)::text[]))
      AND (sqlc.arg(fact_key_prefix)::text = '' OR df.fact_key LIKE sqlc.arg(fact_key_prefix)::text || '%')
      AND (
          (sqlc.narg(as_of)::timestamptz IS NULL AND df.valid_to IS NULL)
          OR (sqlc.narg(as_of)::timestamptz IS NOT NULL AND df.valid_from <= sqlc.narg(as_of)::timestamptz AND (df.valid_to IS NULL OR df.valid_to > sqlc.narg(as_of)::timestamptz))
      )
    ORDER BY e.document_id, df.polarity, mt.similarity DESC, e.document_fact_id ASC
)
SELECT b.document_id,
       b.document_fact_id,
       b.fact_key,
       b.polarity,
       b.value_text,
       b.similarity
FROM best_per_doc b
JOIN documents d ON d.id = b.document_id
WHERE (sqlc.narg(sources)::text[] IS NULL OR d.source = ANY(sqlc.narg(sources)::text[]))
  AND (sqlc.narg(as_of)::timestamptz IS NOT NULL OR d.deleted_at IS NULL);

-- name: SearchFactEmbeddingsForSmallCandidates :many
WITH doc_embs AS MATERIALIZED (
    SELECT e.document_id,
           e.document_fact_id,
           e.text_hash
    FROM embeddings e
    WHERE e.target_kind = 'fact'
      AND e.model = sqlc.arg(model)
      AND e.dims = sqlc.arg(dims)
      AND e.text_hash IS NOT NULL
      AND e.document_id = ANY(sqlc.arg(document_ids)::text[])
),
unique_hashes AS MATERIALIZED (
    SELECT DISTINCT text_hash
    FROM doc_embs
),
matched_texts AS MATERIALIZED (
    SELECT c.text_hash,
           (1.0 - (c.embedding <=> sqlc.arg(query_vector)::halfvec))::float8 AS similarity
    FROM unique_hashes uh
    JOIN fact_embedding_cache c
      ON c.model = sqlc.arg(model)
     AND c.dims = sqlc.arg(dims)
     AND c.text_hash = uh.text_hash
    WHERE (c.embedding <=> sqlc.arg(query_vector)::halfvec) <= (1.0 - sqlc.arg(min_similarity)::float8)
)
SELECT de.document_id,
       de.document_fact_id,
       df.fact_key,
       df.polarity,
       df.value_text,
       mt.similarity
FROM matched_texts mt
JOIN doc_embs de ON de.text_hash = mt.text_hash
JOIN document_facts df ON df.id = de.document_fact_id
JOIN documents d ON d.id = de.document_id
WHERE (sqlc.narg(sources)::text[] IS NULL OR d.source = ANY(sqlc.narg(sources)::text[]))
  AND (sqlc.narg(fact_keys)::text[] IS NULL OR df.fact_key = ANY(sqlc.narg(fact_keys)::text[]))
  AND (sqlc.arg(fact_key_prefix)::text = '' OR df.fact_key LIKE sqlc.arg(fact_key_prefix)::text || '%')
  AND (
      (sqlc.narg(as_of)::timestamptz IS NULL AND d.deleted_at IS NULL AND df.valid_to IS NULL)
      OR (sqlc.narg(as_of)::timestamptz IS NOT NULL AND df.valid_from <= sqlc.narg(as_of)::timestamptz AND (df.valid_to IS NULL OR df.valid_to > sqlc.narg(as_of)::timestamptz))
  );

-- name: SearchFactEmbeddingsForDocuments :many
WITH matched_texts AS MATERIALIZED (
    SELECT c.text_hash,
           (1.0 - (c.embedding <=> sqlc.arg(query_vector)::halfvec))::float8 AS similarity
    FROM fact_embedding_cache c
    WHERE c.model = sqlc.arg(model)
      AND c.dims = sqlc.arg(dims)
      AND (c.embedding <=> sqlc.arg(query_vector)::halfvec) <= (1.0 - sqlc.arg(min_similarity)::float8)
),
cand AS MATERIALIZED (
    SELECT d.id AS document_id
    FROM unnest(sqlc.arg(document_ids)::text[]) AS u(document_id)
    JOIN documents d ON d.id = u.document_id
    WHERE (sqlc.narg(sources)::text[] IS NULL OR d.source = ANY(sqlc.narg(sources)::text[]))
      AND (sqlc.narg(as_of)::timestamptz IS NOT NULL OR d.deleted_at IS NULL)
),
matched_embs AS MATERIALIZED (
    SELECT e.document_id,
           e.document_fact_id,
           mt.similarity
    FROM matched_texts mt
    JOIN embeddings e
      ON e.target_kind = 'fact'
     AND e.model = sqlc.arg(model)
     AND e.dims = sqlc.arg(dims)
     AND e.text_hash = mt.text_hash
),
scoped_embs AS MATERIALIZED (
    SELECT me.document_id,
           me.document_fact_id,
           me.similarity
    FROM matched_embs me
    JOIN cand ON cand.document_id = me.document_id
)
SELECT DISTINCT ON (se.document_id, df.polarity)
       se.document_id,
       se.document_fact_id,
       df.fact_key,
       df.polarity,
       df.value_text,
       se.similarity
FROM scoped_embs se
JOIN document_facts df ON df.id = se.document_fact_id
WHERE (sqlc.narg(fact_keys)::text[] IS NULL OR df.fact_key = ANY(sqlc.narg(fact_keys)::text[]))
  AND (sqlc.arg(fact_key_prefix)::text = '' OR df.fact_key LIKE sqlc.arg(fact_key_prefix)::text || '%')
  AND (
      (sqlc.narg(as_of)::timestamptz IS NULL AND df.valid_to IS NULL)
      OR (sqlc.narg(as_of)::timestamptz IS NOT NULL AND df.valid_from <= sqlc.narg(as_of)::timestamptz AND (df.valid_to IS NULL OR df.valid_to > sqlc.narg(as_of)::timestamptz))
  )
ORDER BY se.document_id, df.polarity, se.similarity DESC, se.document_fact_id ASC;

-- name: GetQueryEmbeddingCache :one
SELECT embedding::text AS vector_text
FROM query_embedding_cache
WHERE model = $1
  AND dims = $2
  AND task_type = $3
  AND query_text = $4;

-- name: UpsertQueryEmbeddingCache :exec
INSERT INTO query_embedding_cache (model, dims, task_type, query_text, embedding)
VALUES ($1, $2, $3, $4, $5::text::halfvec)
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

-- name: GetFactEmbeddingCacheHits :many
SELECT text_hash
FROM fact_embedding_cache
WHERE model = $1
  AND dims = $2
  AND text_hash = ANY($3::text[]);

-- name: UpsertFactEmbeddingCache :exec
INSERT INTO fact_embedding_cache (model, dims, text_hash, embedding)
VALUES ($1, $2, $3, $4::text::halfvec)
ON CONFLICT (model, dims, text_hash) DO UPDATE
SET embedding = EXCLUDED.embedding,
    created_at = now();

-- name: ListFactEmbeddingsByFactIDs :many
SELECT e.document_fact_id,
       e.model,
       e.dims,
       e.text_hash,
       CASE WHEN (e.model || ':' || e.dims::text || ':' || e.text_hash) IN (SELECT unnest(sqlc.arg(known_keys)::text[]))
            THEN '' ELSE c.embedding::text END AS embedding_text
FROM embeddings e
JOIN fact_embedding_cache c
  ON c.model = e.model
 AND c.dims = e.dims
 AND c.text_hash = e.text_hash
WHERE e.target_kind = 'fact'
  AND e.document_fact_id = ANY(sqlc.arg(fact_ids)::bigint[])
  AND e.text_hash IS NOT NULL
ORDER BY e.document_fact_id ASC, e.model ASC;
