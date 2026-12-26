-- +goose Up
-- Exact parallel threshold scan replaced top-K HNSW lookups on fact_embedding_cache
-- so broad concepts and NOT predicates keep 100% recall with no RowLimit cap.
-- Dropping the unused 768-d HNSW index frees disk/shared_buffers and eliminates
-- HNSW graph insert overhead during fact embedding ingestion.
DROP INDEX IF EXISTS idx_fact_embedding_cache_hnsw_768;

-- +goose Down
CREATE INDEX IF NOT EXISTS idx_fact_embedding_cache_hnsw_768
    ON fact_embedding_cache USING hnsw ((embedding::halfvec(768)) halfvec_cosine_ops)
    WHERE dims = 768;
