-- +goose Up
ALTER TABLE extraction_jobs
    ADD COLUMN document_fact_id BIGINT REFERENCES document_facts(id) ON DELETE CASCADE;

CREATE INDEX idx_extraction_jobs_kind_claimable
    ON extraction_jobs (job_kind, next_run_at, id)
    WHERE status = 'pending';

CREATE INDEX idx_extraction_jobs_document_fact
    ON extraction_jobs (document_fact_id, profile_name)
    WHERE document_fact_id IS NOT NULL;

-- +goose Down
DROP INDEX IF EXISTS idx_extraction_jobs_document_fact;
DROP INDEX IF EXISTS idx_extraction_jobs_kind_claimable;
ALTER TABLE extraction_jobs
    DROP COLUMN IF EXISTS document_fact_id;
