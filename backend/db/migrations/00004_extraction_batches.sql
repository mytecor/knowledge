-- +goose Up
CREATE TABLE extraction_batches (
    id BIGSERIAL PRIMARY KEY,
    provider_batch_id TEXT UNIQUE,
    input_file_id TEXT,
    output_file_id TEXT,
    profile_name TEXT NOT NULL,
    profile_version INT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'collecting' CHECK (
        status IN ('collecting', 'prepared', 'uploaded', 'submitted', 'in_progress', 'completed', 'imported', 'failed', 'expired', 'cancelled')
    ),
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    imported_at TIMESTAMPTZ
);

CREATE INDEX idx_extraction_batches_open
    ON extraction_batches (created_at, id)
    WHERE imported_at IS NULL;

ALTER TABLE extraction_jobs
    DROP CONSTRAINT IF EXISTS extraction_jobs_status_check;

ALTER TABLE extraction_jobs
    ADD CONSTRAINT extraction_jobs_status_check
    CHECK (status IN ('pending', 'running', 'batched', 'completed', 'failed', 'stale'));

ALTER TABLE extraction_jobs
    ADD COLUMN batch_id BIGINT REFERENCES extraction_batches(id) ON DELETE SET NULL;

DROP INDEX IF EXISTS uq_extraction_jobs_active_dedupe;
CREATE UNIQUE INDEX uq_extraction_jobs_active_dedupe
    ON extraction_jobs (dedupe_key)
    WHERE status IN ('pending', 'running', 'batched');

CREATE TABLE extraction_batch_items (
    batch_id BIGINT NOT NULL REFERENCES extraction_batches(id) ON DELETE CASCADE,
    custom_id TEXT NOT NULL,
    job_id BIGINT NOT NULL REFERENCES extraction_jobs(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    document_id TEXT,
    revision_id BIGINT,
    request_body JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed', 'failed', 'stale')),
    last_error TEXT,
    PRIMARY KEY (batch_id, custom_id)
);

CREATE INDEX idx_extraction_batch_items_job ON extraction_batch_items (job_id);

-- +goose Down
DROP TABLE IF EXISTS extraction_batch_items;

DROP INDEX IF EXISTS uq_extraction_jobs_active_dedupe;
CREATE UNIQUE INDEX uq_extraction_jobs_active_dedupe
    ON extraction_jobs (dedupe_key)
    WHERE status IN ('pending', 'running');

ALTER TABLE extraction_jobs DROP COLUMN IF EXISTS batch_id;
ALTER TABLE extraction_jobs DROP CONSTRAINT IF EXISTS extraction_jobs_status_check;
ALTER TABLE extraction_jobs
    ADD CONSTRAINT extraction_jobs_status_check
    CHECK (status IN ('pending', 'running', 'completed', 'failed', 'stale'));

DROP TABLE IF EXISTS extraction_batches;
