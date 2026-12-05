-- +goose Up
DELETE FROM embeddings
WHERE target_kind <> 'fact'
   OR document_fact_id IS NULL
   OR document_id IS NULL;

DELETE FROM extraction_jobs
WHERE job_kind = 'embed_content';

DROP INDEX IF EXISTS uq_embeddings_content_model;

ALTER TABLE embeddings
    DROP CONSTRAINT IF EXISTS embeddings_target_kind_check;

ALTER TABLE embeddings
    ALTER COLUMN target_kind SET DEFAULT 'fact';

ALTER TABLE embeddings
    ADD CONSTRAINT embeddings_target_kind_check
    CHECK (target_kind = 'fact');

ALTER TABLE embeddings
    ADD CONSTRAINT embeddings_fact_ref_check
    CHECK (document_fact_id IS NOT NULL AND document_id IS NOT NULL);

ALTER TABLE extraction_jobs
    DROP CONSTRAINT IF EXISTS extraction_jobs_job_kind_check;

ALTER TABLE extraction_jobs
    ADD CONSTRAINT extraction_jobs_job_kind_check
    CHECK (job_kind IN ('extract_facts', 'embed_fact'));

-- +goose Down
ALTER TABLE extraction_jobs
    DROP CONSTRAINT IF EXISTS extraction_jobs_job_kind_check;

ALTER TABLE extraction_jobs
    ADD CONSTRAINT extraction_jobs_job_kind_check
    CHECK (job_kind IN ('extract_facts', 'embed_content', 'embed_fact'));

ALTER TABLE embeddings
    DROP CONSTRAINT IF EXISTS embeddings_fact_ref_check;

ALTER TABLE embeddings
    DROP CONSTRAINT IF EXISTS embeddings_target_kind_check;

ALTER TABLE embeddings
    ALTER COLUMN target_kind DROP DEFAULT;

ALTER TABLE embeddings
    ADD CONSTRAINT embeddings_target_kind_check
    CHECK (target_kind IN ('fact', 'content_text', 'content_image'));

CREATE UNIQUE INDEX IF NOT EXISTS uq_embeddings_content_model
    ON embeddings (target_kind, content_hash, model)
    WHERE content_hash IS NOT NULL AND document_fact_id IS NULL;
