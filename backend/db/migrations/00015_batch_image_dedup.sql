-- +goose Up
-- Stable upload plan across restarts. Only representatives are sent to the provider.
ALTER TABLE extraction_batch_items
    ADD COLUMN representative_id text,
    ADD COLUMN reused_hash text,
    ADD CONSTRAINT batch_one_representative CHECK (representative_id IS NULL OR reused_hash IS NULL),
    ADD CONSTRAINT batch_image_representative_fk
        FOREIGN KEY (batch_id, representative_id)
        REFERENCES extraction_batch_items(batch_id, custom_id) ON DELETE CASCADE,
    ADD CONSTRAINT batch_image_not_self CHECK (representative_id <> custom_id);

CREATE TABLE image_embedding_cache (
    content_hash text NOT NULL REFERENCES contents(content_hash) ON DELETE CASCADE,
    model text NOT NULL,
    embedding real[] NOT NULL CHECK (cardinality(embedding) = 768),
    PRIMARY KEY (content_hash, model)
);

CREATE INDEX image_embedding_nearest ON image_embedding_cache
    USING hnsw ((embedding::vector(768)) vector_cosine_ops);
CREATE INDEX batch_image_aliases ON extraction_batch_items (content_hash)
    WHERE representative_id IS NOT NULL OR reused_hash IS NOT NULL;

-- +goose Down
DROP INDEX batch_image_aliases;
DROP TABLE image_embedding_cache;
ALTER TABLE extraction_batch_items DROP COLUMN representative_id, DROP COLUMN reused_hash;
