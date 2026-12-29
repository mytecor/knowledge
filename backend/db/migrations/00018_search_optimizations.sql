-- +goose Up
-- 1. Enable pg_trgm for fast substring ("contains") matching on normalized fact text.
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 2. Upgrade partial indexes on document_facts with INCLUDE columns for Index-Only Scans
--    and add functional normalized-text and trigram indexes matching buildSQLValuePushdown.
DROP INDEX IF EXISTS idx_document_facts_key_num_active;
CREATE INDEX idx_document_facts_key_num_active
    ON document_facts (fact_key, value_num)
    INCLUDE (document_id, polarity, confidence, value_unit)
    WHERE valid_to IS NULL AND value_num IS NOT NULL;

DROP INDEX IF EXISTS idx_document_facts_key_bool_active;
CREATE INDEX idx_document_facts_key_bool_active
    ON document_facts (fact_key, value_bool)
    INCLUDE (document_id, polarity, confidence)
    WHERE valid_to IS NULL AND value_bool IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_document_facts_key_text_norm_active
    ON document_facts (fact_key, LOWER(btrim(value_text)))
    INCLUDE (document_id, polarity, confidence)
    WHERE valid_to IS NULL AND value_text IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_document_facts_value_text_trgm_active
    ON document_facts USING gin (LOWER(btrim(value_text)) gin_trgm_ops)
    WHERE valid_to IS NULL AND value_text IS NOT NULL;

-- 3. Compact 8-byte surrogate cache_id link from embeddings -> fact_embedding_cache,
--    replacing the wide (model, dims, text_hash, document_id) index.
ALTER TABLE fact_embedding_cache
    ADD COLUMN IF NOT EXISTS id BIGSERIAL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_fact_embedding_cache_id
    ON fact_embedding_cache (id);

ALTER TABLE embeddings
    ADD COLUMN IF NOT EXISTS cache_id BIGINT;

UPDATE embeddings e
SET cache_id = c.id
FROM fact_embedding_cache c
WHERE e.cache_id IS NULL
  AND e.target_kind = 'fact'
  AND e.text_hash IS NOT NULL
  AND c.model = e.model
  AND c.dims = e.dims
  AND c.text_hash = e.text_hash;

-- +goose StatementBegin
CREATE OR REPLACE FUNCTION embeddings_sync_cache_id()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.target_kind = 'fact' AND NEW.text_hash IS NOT NULL THEN
        IF NEW.cache_id IS NULL
           OR TG_OP = 'INSERT'
           OR NEW.model IS DISTINCT FROM OLD.model
           OR NEW.dims IS DISTINCT FROM OLD.dims
           OR NEW.text_hash IS DISTINCT FROM OLD.text_hash THEN
            SELECT c.id INTO NEW.cache_id
            FROM fact_embedding_cache c
            WHERE c.model = NEW.model
              AND c.dims = NEW.dims
              AND c.text_hash = NEW.text_hash;
        END IF;
    ELSE
        NEW.cache_id := NULL;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
-- +goose StatementEnd

DROP TRIGGER IF EXISTS trg_embeddings_sync_cache_id ON embeddings;
CREATE TRIGGER trg_embeddings_sync_cache_id
    BEFORE INSERT OR UPDATE OF target_kind, model, dims, text_hash, cache_id
    ON embeddings
    FOR EACH ROW
    EXECUTE FUNCTION embeddings_sync_cache_id();

CREATE INDEX IF NOT EXISTS idx_embeddings_cache_id_doc
    ON embeddings (cache_id, document_id)
    WHERE target_kind = 'fact' AND cache_id IS NOT NULL;

DROP INDEX IF EXISTS idx_embeddings_model_dims_text_hash_doc;

-- +goose Down
CREATE INDEX IF NOT EXISTS idx_embeddings_model_dims_text_hash_doc
    ON embeddings (model, dims, text_hash, document_id)
    WHERE target_kind = 'fact' AND text_hash IS NOT NULL;

DROP INDEX IF EXISTS idx_embeddings_cache_id_doc;
DROP TRIGGER IF EXISTS trg_embeddings_sync_cache_id ON embeddings;
DROP FUNCTION IF EXISTS embeddings_sync_cache_id();

ALTER TABLE embeddings
    DROP COLUMN IF EXISTS cache_id;

DROP INDEX IF EXISTS uq_fact_embedding_cache_id;

ALTER TABLE fact_embedding_cache
    DROP COLUMN IF EXISTS id;

DROP INDEX IF EXISTS idx_document_facts_value_text_trgm_active;
DROP INDEX IF EXISTS idx_document_facts_key_text_norm_active;

DROP INDEX IF EXISTS idx_document_facts_key_bool_active;
CREATE INDEX idx_document_facts_key_bool_active
    ON document_facts (fact_key, value_bool)
    WHERE valid_to IS NULL AND value_bool IS NOT NULL;

DROP INDEX IF EXISTS idx_document_facts_key_num_active;
CREATE INDEX idx_document_facts_key_num_active
    ON document_facts (fact_key, value_num)
    WHERE valid_to IS NULL AND value_num IS NOT NULL;
