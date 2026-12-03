package knowledge

import (
	"context"
	"fmt"
	"log/slog"
	"strings"
	"time"

	"github.com/jackc/pgx/v5/pgtype"

	"knowledge/backend/internal/db"
	"knowledge/backend/internal/llmclient"
)

// FactEmbedder abstracts POST /v1/embeddings calls for testability.
type FactEmbedder interface {
	CreateEmbeddings(ctx context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error)
}

// EmbeddingWorkerConfig controls batching, polling, and retry cadence for EmbeddingWorker.
type EmbeddingWorkerConfig struct {
	Model        string
	Dims         int32
	BatchSize    int32
	PollInterval time.Duration
	LeaseEvery   time.Duration
	RetryBase    time.Duration
}

// EmbeddingWorker processes embed_fact jobs in batches via POST /v1/embeddings
// and performs idle background backfill for active statement/string facts missing embeddings.
type EmbeddingWorker struct {
	svc    *Service
	client FactEmbedder
	logger *slog.Logger
	cfg    EmbeddingWorkerConfig
}

// NewEmbeddingWorker constructs an independent background worker for embed_fact jobs.
func NewEmbeddingWorker(svc *Service, client FactEmbedder, logger *slog.Logger, cfg EmbeddingWorkerConfig) *EmbeddingWorker {
	if logger == nil {
		logger = slog.Default()
	}
	cfg.Model = strings.TrimSpace(cfg.Model)
	if cfg.Dims <= 0 {
		cfg.Dims = llmclient.DefaultEmbeddingDims
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 32
	}
	if cfg.BatchSize > llmclient.MaxEmbeddingBatchSize {
		cfg.BatchSize = llmclient.MaxEmbeddingBatchSize
	}
	if cfg.PollInterval <= 0 {
		cfg.PollInterval = 2 * time.Second
	}
	if cfg.LeaseEvery <= 0 {
		cfg.LeaseEvery = 60 * time.Second
	}
	if cfg.RetryBase <= 0 {
		cfg.RetryBase = 2 * time.Second
	}
	return &EmbeddingWorker{
		svc:    svc,
		client: client,
		logger: logger,
		cfg:    cfg,
	}
}

// IsEmbeddableFactType reports whether a fact_type should be automatically embedded.
func IsEmbeddableFactType(ft FactType) bool {
	return ft == FactTypeStatement || ft == FactTypeString
}

// FormatFactForEmbedding formats a fact into the canonical "<fact_key>: <value_text>" string.
func FormatFactForEmbedding(factKey, valueText string) string {
	key := strings.TrimSpace(factKey)
	val := strings.TrimSpace(valueText)
	if val == "" {
		return ""
	}
	if key == "" {
		return val
	}
	return key + ": " + val
}

// Run loops ProcessBatch until ctx is cancelled.
func (w *EmbeddingWorker) Run(ctx context.Context) {
	ticker := time.NewTicker(w.cfg.PollInterval)
	defer ticker.Stop()

	for {
		processed, err := w.ProcessBatch(ctx)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			w.logger.Error("embedding worker batch failed", "error", err)
		}
		if processed > 0 && err == nil {
			continue
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}

// ProcessBatch claims up to BatchSize pending embed_fact jobs and computes their embeddings.
// When no pending embed_fact jobs exist, it opportunistically enqueues a batch of active
// statement/string facts missing an embedding for (Model, Dims) and processes them.
func (w *EmbeddingWorker) ProcessBatch(ctx context.Context) (int, error) {
	if w.cfg.Model == "" || w.client == nil {
		return 0, nil
	}

	_, _ = w.svc.queries.FailExhaustedExpiredJobs(ctx)

	jobs, err := w.svc.queries.ClaimNextFactEmbeddingJobs(ctx, db.ClaimNextFactEmbeddingJobsParams{
		Model:        w.cfg.Model,
		LimitRows:    w.cfg.BatchSize,
		LeaseSeconds: w.cfg.LeaseEvery.Seconds(),
	})
	if err != nil {
		return 0, fmt.Errorf("claim embed_fact jobs: %w", err)
	}

	// Priority 2: idle background backfill when no pending embed_fact jobs exist.
	if len(jobs) == 0 {
		enqueued, err := w.svc.queries.EnqueueIdleFactEmbeddingBackfill(ctx, db.EnqueueIdleFactEmbeddingBackfillParams{
			Model:     w.cfg.Model,
			Dims:      w.cfg.Dims,
			LimitRows: w.cfg.BatchSize,
		})
		if err != nil {
			return 0, fmt.Errorf("enqueue idle fact embedding backfill: %w", err)
		}
		if enqueued == 0 {
			return 0, nil
		}
		jobs, err = w.svc.queries.ClaimNextFactEmbeddingJobs(ctx, db.ClaimNextFactEmbeddingJobsParams{
			Model:        w.cfg.Model,
			LimitRows:    w.cfg.BatchSize,
			LeaseSeconds: w.cfg.LeaseEvery.Seconds(),
		})
		if err != nil {
			return 0, fmt.Errorf("claim backfilled embed_fact jobs: %w", err)
		}
		if len(jobs) == 0 {
			return 0, nil
		}
	}

	liveJobs := make([]db.ClaimNextFactEmbeddingJobsRow, 0, len(jobs))
	texts := make([]string, 0, len(jobs))

	for _, job := range jobs {
		if !job.DocumentFactID.Valid || !job.FactKey.Valid || job.ValidTo.Valid || job.DeletedAt.Valid {
			_ = w.svc.queries.MarkExtractionJobStale(ctx, db.MarkExtractionJobStaleParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: "fact is closed or document deleted", Valid: true},
			})
			continue
		}
		if !job.FactType.Valid || !IsEmbeddableFactType(FactType(job.FactType.String)) || !job.ValueText.Valid {
			_ = w.svc.queries.CompleteExtractionJob(ctx, job.ID)
			continue
		}
		text := FormatFactForEmbedding(job.FactKey.String, job.ValueText.String)
		if text == "" {
			_ = w.svc.queries.CompleteExtractionJob(ctx, job.ID)
			continue
		}
		liveJobs = append(liveJobs, job)
		texts = append(texts, text)
	}

	if len(liveJobs) == 0 {
		return len(jobs), nil
	}

	if err := w.embedAndStoreBatch(ctx, liveJobs, texts); err != nil {
		return len(jobs), err
	}
	return len(jobs), nil
}

func (w *EmbeddingWorker) embedAndStoreBatch(
	ctx context.Context,
	jobs []db.ClaimNextFactEmbeddingJobsRow,
	texts []string,
) error {
	vectors, err := w.client.CreateEmbeddings(ctx, llmclient.EmbeddingsRequest{
		Model:      w.cfg.Model,
		Input:      texts,
		Dimensions: int(w.cfg.Dims),
		TaskType:   llmclient.TaskTypeRetrievalDocument,
		Truncate:   true,
	})
	if err != nil {
		if isRetryableExtractionError(err) {
			for _, job := range jobs {
				delay := w.backoffDelay(job.Attempts)
				_ = w.svc.queries.RetryExtractionJob(ctx, db.RetryExtractionJobParams{
					ID:           job.ID,
					LastError:    pgtype.Text{String: err.Error(), Valid: true},
					DelaySeconds: delay.Seconds(),
				})
			}
			return err
		}

		// Non-retryable error on a multi-item batch: fall back to single-item calls
		// so one problematic fact does not fail the entire batch.
		if len(jobs) > 1 {
			var firstErr error
			for i, job := range jobs {
				if singleErr := w.embedAndStoreBatch(ctx, []db.ClaimNextFactEmbeddingJobsRow{job}, []string{texts[i]}); singleErr != nil && firstErr == nil {
					firstErr = singleErr
				}
			}
			return firstErr
		}

		_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
			ID:        jobs[0].ID,
			LastError: pgtype.Text{String: err.Error(), Valid: true},
		})
		return err
	}

	for i, job := range jobs {
		vec := vectors[i]
		docID := job.DocumentID
		if !docID.Valid {
			_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: "embed_fact job missing document_id", Valid: true},
			})
			continue
		}
		if _, err := w.svc.queries.UpsertFactEmbedding(ctx, db.UpsertFactEmbeddingParams{
			DocumentID:     docID,
			DocumentFactID: job.DocumentFactID,
			ContentHash:    job.ContentHash,
			Model:          w.cfg.Model,
			Dims:           int32(len(vec)),
			Column6:        FormatVector(vec),
		}); err != nil {
			delay := w.backoffDelay(job.Attempts)
			_ = w.svc.queries.RetryExtractionJob(ctx, db.RetryExtractionJobParams{
				ID:           job.ID,
				LastError:    pgtype.Text{String: err.Error(), Valid: true},
				DelaySeconds: delay.Seconds(),
			})
			continue
		}
		_ = w.svc.queries.CompleteExtractionJob(ctx, job.ID)
	}
	return nil
}

func (w *EmbeddingWorker) backoffDelay(attempts int32) time.Duration {
	if attempts < 1 {
		attempts = 1
	}
	shift := min(attempts-1, 5)
	delay := w.cfg.RetryBase * time.Duration(1<<shift)
	if delay > 60*time.Second {
		return 60 * time.Second
	}
	return delay
}
