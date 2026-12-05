-- +goose Up
ALTER TABLE extraction_jobs
    DROP CONSTRAINT IF EXISTS extraction_jobs_status_check;

ALTER TABLE extraction_jobs
    ADD CONSTRAINT extraction_jobs_status_check
    CHECK (status IN ('pending', 'running', 'batched', 'completed', 'failed', 'stale', 'cancelled'));

-- +goose Down
UPDATE extraction_jobs
SET status = 'failed',
    last_error = COALESCE(last_error, 'cancelled')
WHERE status = 'cancelled';

ALTER TABLE extraction_jobs
    DROP CONSTRAINT IF EXISTS extraction_jobs_status_check;

ALTER TABLE extraction_jobs
    ADD CONSTRAINT extraction_jobs_status_check
    CHECK (status IN ('pending', 'running', 'batched', 'completed', 'failed', 'stale'));
