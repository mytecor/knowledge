-- +goose Up
ALTER TABLE extraction_jobs
    ADD COLUMN next_run_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    ADD COLUMN locked_until TIMESTAMPTZ,
    ADD COLUMN max_attempts INT NOT NULL DEFAULT 5;

DROP INDEX IF EXISTS idx_extraction_jobs_pending;

CREATE INDEX idx_extraction_jobs_claimable
    ON extraction_jobs (next_run_at, id)
    WHERE status = 'pending';

CREATE INDEX idx_extraction_jobs_running_lease
    ON extraction_jobs (locked_until, id)
    WHERE status = 'running';

ALTER TABLE knowledge_events
    ADD COLUMN txid xid8 NOT NULL DEFAULT pg_current_xact_id();

CREATE INDEX idx_knowledge_events_txid
    ON knowledge_events (txid);

-- +goose Down
DROP INDEX IF EXISTS idx_knowledge_events_txid;
ALTER TABLE knowledge_events DROP COLUMN IF EXISTS txid;

DROP INDEX IF EXISTS idx_extraction_jobs_running_lease;
DROP INDEX IF EXISTS idx_extraction_jobs_claimable;
CREATE INDEX idx_extraction_jobs_pending
    ON extraction_jobs (created_at)
    WHERE status = 'pending';

ALTER TABLE extraction_jobs
    DROP COLUMN IF EXISTS max_attempts,
    DROP COLUMN IF EXISTS locked_until,
    DROP COLUMN IF EXISTS next_run_at;
