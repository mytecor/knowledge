-- +goose Up
CREATE INDEX IF NOT EXISTS idx_embeddings_fact_hnsw_768
    ON embeddings USING hnsw ((embedding::vector(768)) vector_cosine_ops)
    WHERE target_kind = 'fact' AND dims = 768;

CREATE TABLE IF NOT EXISTS query_embedding_cache (
    model TEXT NOT NULL,
    dims INT NOT NULL CHECK (dims > 0),
    task_type TEXT NOT NULL,
    query_text TEXT NOT NULL,
    embedding vector NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (model, dims, task_type, query_text)
);

-- +goose Down
DROP TABLE IF EXISTS query_embedding_cache;
DROP INDEX IF EXISTS idx_embeddings_fact_hnsw_768;
