-- +goose Up
-- Store unique fact vectors once in fact_embedding_cache as halfvec (inline for 768d,
-- avoiding TOAST fetches and halving storage/index footprint), and link per-fact rows
-- in embeddings via text_hash instead of duplicating raw vector blobs.
DROP INDEX IF EXISTS idx_embeddings_fact_hnsw_768;

ALTER TABLE fact_embedding_cache
    ALTER COLUMN embedding TYPE halfvec USING embedding::halfvec;

ALTER TABLE query_embedding_cache
    ALTER COLUMN embedding TYPE halfvec USING embedding::halfvec;

ALTER TABLE embeddings
    ADD COLUMN IF NOT EXISTS text_hash TEXT;

ALTER TABLE embeddings
    ALTER COLUMN embedding DROP NOT NULL;

UPDATE embeddings e
SET text_hash = encode(
    sha256(
        convert_to(
            CASE
                WHEN btrim(df.fact_key) <> '' THEN btrim(df.fact_key) || ': ' || btrim(df.value_text)
                ELSE btrim(df.value_text)
            END,
            'UTF8'
        )
    ),
    'hex'
)
FROM document_facts df
WHERE e.target_kind = 'fact'
  AND e.document_fact_id = df.id
  AND e.text_hash IS NULL
  AND df.value_text IS NOT NULL
  AND btrim(df.value_text) <> '';

UPDATE embeddings
SET text_hash = 'vec:' || encode(sha256(convert_to(embedding::text, 'UTF8')), 'hex')
WHERE text_hash IS NULL
  AND embedding IS NOT NULL;

INSERT INTO fact_embedding_cache (model, dims, text_hash, embedding)
SELECT DISTINCT ON (e.model, e.dims, e.text_hash)
       e.model,
       e.dims,
       e.text_hash,
       e.embedding::halfvec
FROM embeddings e
WHERE e.text_hash IS NOT NULL
  AND e.embedding IS NOT NULL
ON CONFLICT (model, dims, text_hash) DO NOTHING;

UPDATE embeddings
SET embedding = NULL
WHERE text_hash IS NOT NULL
  AND embedding IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_embeddings_model_dims_text_hash_doc
    ON embeddings (model, dims, text_hash, document_id)
    WHERE target_kind = 'fact' AND text_hash IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_fact_embedding_cache_hnsw_768
    ON fact_embedding_cache USING hnsw ((embedding::halfvec(768)) halfvec_cosine_ops)
    WHERE dims = 768;

-- +goose Down
DROP INDEX IF EXISTS idx_fact_embedding_cache_hnsw_768;
DROP INDEX IF EXISTS idx_embeddings_model_dims_text_hash_doc;

UPDATE embeddings e
SET embedding = c.embedding::vector
FROM fact_embedding_cache c
WHERE e.embedding IS NULL
  AND e.text_hash IS NOT NULL
  AND c.model = e.model
  AND c.dims = e.dims
  AND c.text_hash = e.text_hash;

ALTER TABLE embeddings
    ALTER COLUMN embedding SET NOT NULL;

ALTER TABLE embeddings
    DROP COLUMN IF EXISTS text_hash;

ALTER TABLE query_embedding_cache
    ALTER COLUMN embedding TYPE vector USING embedding::vector;

ALTER TABLE fact_embedding_cache
    ALTER COLUMN embedding TYPE vector USING embedding::vector;

CREATE INDEX IF NOT EXISTS idx_embeddings_fact_hnsw_768
    ON embeddings USING hnsw ((embedding::vector(768)) vector_cosine_ops)
    WHERE target_kind = 'fact' AND dims = 768;
