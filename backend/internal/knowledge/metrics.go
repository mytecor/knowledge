package knowledge

import (
	"context"
	"fmt"
	"time"

	"github.com/jackc/pgx/v5/pgtype"
)

// WorkerMetrics observes background worker job outcomes, latency, and errors.
type WorkerMetrics interface {
	ObserveWorkerJob(worker, outcome string, duration time.Duration)
	IncWorkerError(worker, stage string)
}

// QueueJobCount represents the number of extraction_jobs rows for a (job_kind, status) pair.
type QueueJobCount struct {
	JobKind string
	Status  string
	Count   int64
}

// QueueStats summarizes current PostgreSQL queue depth for jobs and batches.
type QueueStats struct {
	Jobs    []QueueJobCount
	Batches map[string]int64
}

// QueueStats queries current job and batch counts grouped by kind and status.
func (s *Service) QueueStats(ctx context.Context) (*QueueStats, error) {
	jobRows, err := s.queries.CountExtractionJobsByKindAndStatus(ctx)
	if err != nil {
		return nil, fmt.Errorf("count extraction jobs by kind and status: %w", err)
	}
	batchRows, err := s.queries.CountExtractionBatchesByStatus(ctx, pgtype.Text{})
	if err != nil {
		return nil, fmt.Errorf("count extraction batches by status: %w", err)
	}

	jobs := make([]QueueJobCount, 0, len(jobRows))
	for _, r := range jobRows {
		jobs = append(jobs, QueueJobCount{
			JobKind: r.JobKind,
			Status:  r.Status,
			Count:   r.Count,
		})
	}
	batches := make(map[string]int64, len(batchRows))
	for _, r := range batchRows {
		batches[r.Status] = r.Count
	}
	return &QueueStats{
		Jobs:    jobs,
		Batches: batches,
	}, nil
}
