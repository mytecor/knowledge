package knowledge

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgtype"

	"github.com/mytecor/knowledge/backend/internal/db"
)

// GetJob returns a single extraction_jobs record by ID.
func (s *Service) GetJob(ctx context.Context, id int64) (*JobView, error) {
	if id <= 0 {
		return nil, fmt.Errorf("%w: job id must be positive", ErrInvalidInput)
	}
	r, err := s.queries.GetExtractionJob(ctx, id)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, fmt.Errorf("%w: job %d", ErrNotFound, id)
		}
		return nil, fmt.Errorf("get extraction job: %w", err)
	}
	jv := jobViewFromFields(
		r.ID, r.JobKind, r.ContentHash, r.DocumentID, r.RevisionID, r.DocumentFactID,
		r.ProfileName, r.ProfileVersion, r.Status, r.Attempts, r.MaxAttempts,
		r.LastError, r.DedupeKey, r.BatchID, r.NextRunAt, r.LockedUntil, r.CreatedAt, r.UpdatedAt,
	)
	return &jv, nil
}

// RetryJob resets a failed or cancelled extraction_jobs record back to pending.
func (s *Service) RetryJob(ctx context.Context, id int64) (*JobView, error) {
	if id <= 0 {
		return nil, fmt.Errorf("%w: job id must be positive", ErrInvalidInput)
	}
	r, err := s.queries.RetryExtractionJobByID(ctx, id)
	if err != nil {
		var pgErr *pgconn.PgError
		if errors.As(err, &pgErr) && pgErr.Code == "23505" {
			return nil, fmt.Errorf("%w: another active job with the same dedupe_key already exists", ErrConflict)
		}
		if errors.Is(err, pgx.ErrNoRows) {
			existing, getErr := s.queries.GetExtractionJob(ctx, id)
			if getErr != nil {
				if errors.Is(getErr, pgx.ErrNoRows) {
					return nil, fmt.Errorf("%w: job %d", ErrNotFound, id)
				}
				return nil, fmt.Errorf("check extraction job: %w", getErr)
			}
			return nil, fmt.Errorf("%w: job %d is in status %q and cannot be retried (only failed or cancelled jobs can be retried)", ErrConflict, id, existing.Status)
		}
		return nil, fmt.Errorf("retry extraction job: %w", err)
	}
	jv := jobViewFromFields(
		r.ID, r.JobKind, r.ContentHash, r.DocumentID, r.RevisionID, r.DocumentFactID,
		r.ProfileName, r.ProfileVersion, r.Status, r.Attempts, r.MaxAttempts,
		r.LastError, r.DedupeKey, r.BatchID, r.NextRunAt, r.LockedUntil, r.CreatedAt, r.UpdatedAt,
	)
	return &jv, nil
}

// RetryJobs bulk-resets failed or cancelled jobs matching filters back to pending,
// skipping any dedupe_key that already has an active job.
func (s *Service) RetryJobs(ctx context.Context, req RetryJobsRequest) (*RetryJobsResult, error) {
	status := strings.ToLower(strings.TrimSpace(req.Status))
	if status == "" {
		status = "failed"
	}
	if status != "failed" && status != "cancelled" {
		return nil, fmt.Errorf("%w: invalid status %q (expected failed or cancelled)", ErrInvalidInput, req.Status)
	}
	limit := req.Limit
	if limit <= 0 {
		limit = 100
	}
	if limit > 500 {
		limit = 500
	}

	ids, err := s.queries.BulkRetryExtractionJobs(ctx, db.BulkRetryExtractionJobsParams{
		Status:      status,
		JobKind:     optionalText(req.JobKind),
		DocumentID:  optionalText(req.DocumentID),
		ProfileName: optionalText(req.ProfileName),
		LimitRows:   limit,
	})
	if err != nil {
		var pgErr *pgconn.PgError
		if errors.As(err, &pgErr) && pgErr.Code == "23505" {
			return nil, fmt.Errorf("%w: concurrent active job conflict while retrying jobs", ErrConflict)
		}
		return nil, fmt.Errorf("bulk retry extraction jobs: %w", err)
	}
	if ids == nil {
		ids = []int64{}
	}
	return &RetryJobsResult{
		RetriedCount: len(ids),
		JobIDs:       ids,
	}, nil
}

// CancelJob cancels a single pending extraction_jobs record.
func (s *Service) CancelJob(ctx context.Context, id int64, reason string) (*JobView, error) {
	if id <= 0 {
		return nil, fmt.Errorf("%w: job id must be positive", ErrInvalidInput)
	}
	r, err := s.queries.CancelExtractionJobByID(ctx, db.CancelExtractionJobByIDParams{
		ID:     id,
		Reason: strings.TrimSpace(reason),
	})
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			existing, getErr := s.queries.GetExtractionJob(ctx, id)
			if getErr != nil {
				if errors.Is(getErr, pgx.ErrNoRows) {
					return nil, fmt.Errorf("%w: job %d", ErrNotFound, id)
				}
				return nil, fmt.Errorf("check extraction job: %w", getErr)
			}
			return nil, fmt.Errorf("%w: job %d is in status %q and cannot be cancelled (only pending jobs can be cancelled)", ErrConflict, id, existing.Status)
		}
		return nil, fmt.Errorf("cancel extraction job: %w", err)
	}
	jv := jobViewFromFields(
		r.ID, r.JobKind, r.ContentHash, r.DocumentID, r.RevisionID, r.DocumentFactID,
		r.ProfileName, r.ProfileVersion, r.Status, r.Attempts, r.MaxAttempts,
		r.LastError, r.DedupeKey, r.BatchID, r.NextRunAt, r.LockedUntil, r.CreatedAt, r.UpdatedAt,
	)
	return &jv, nil
}

// CancelJobs bulk-cancels pending extraction_jobs matching filters.
func (s *Service) CancelJobs(ctx context.Context, req CancelJobsRequest) (*CancelJobsResult, error) {
	limit := req.Limit
	if limit <= 0 {
		limit = 100
	}
	if limit > 500 {
		limit = 500
	}
	ids, err := s.queries.BulkCancelExtractionJobs(ctx, db.BulkCancelExtractionJobsParams{
		Reason:      strings.TrimSpace(req.Reason),
		JobKind:     optionalText(req.JobKind),
		DocumentID:  optionalText(req.DocumentID),
		ProfileName: optionalText(req.ProfileName),
		LimitRows:   limit,
	})
	if err != nil {
		return nil, fmt.Errorf("bulk cancel extraction jobs: %w", err)
	}
	if ids == nil {
		ids = []int64{}
	}
	return &CancelJobsResult{
		CancelledCount: len(ids),
		JobIDs:         ids,
	}, nil
}

// ListBatches returns filtered extraction_batches along with aggregated counts by status.
func (s *Service) ListBatches(ctx context.Context, filter ListBatchesFilter) (*BatchListResult, error) {
	limit := filter.Limit
	if limit <= 0 || limit > 500 {
		limit = 50
	}
	offset := filter.Offset
	if offset < 0 {
		offset = 0
	}

	status := optionalText(filter.Status)
	profileName := optionalText(filter.ProfileName)

	rows, err := s.queries.ListExtractionBatches(ctx, db.ListExtractionBatchesParams{
		Status:      status,
		ProfileName: profileName,
		LimitRows:   limit,
		OffsetRows:  offset,
	})
	if err != nil {
		return nil, fmt.Errorf("list extraction batches: %w", err)
	}

	countRows, err := s.queries.CountExtractionBatchesByStatus(ctx, profileName)
	if err != nil {
		return nil, fmt.Errorf("count extraction batches: %w", err)
	}

	counts := make(map[string]int64, len(countRows))
	for _, c := range countRows {
		counts[c.Status] = c.Count
	}

	batches := make([]BatchView, 0, len(rows))
	for _, r := range rows {
		batches = append(batches, batchViewFromFields(
			r.ID, r.ProviderBatchID, r.InputFileID, r.OutputFileID,
			r.ProfileName, r.ProfileVersion, r.Model, r.Status, r.LastError,
			r.ItemCount, r.CreatedAt, r.UpdatedAt, r.ImportedAt,
		))
	}

	return &BatchListResult{
		Batches: batches,
		Counts:  counts,
	}, nil
}

// GetBatch returns detailed information about a single extraction_batches record and its items.
func (s *Service) GetBatch(ctx context.Context, id int64, includeRequests bool) (*BatchDetail, error) {
	if id <= 0 {
		return nil, fmt.Errorf("%w: batch id must be positive", ErrInvalidInput)
	}
	b, err := s.queries.GetExtractionBatch(ctx, id)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, fmt.Errorf("%w: batch %d", ErrNotFound, id)
		}
		return nil, fmt.Errorf("get extraction batch: %w", err)
	}

	itemRows, err := s.queries.ListExtractionBatchItems(ctx, id)
	if err != nil {
		return nil, fmt.Errorf("list extraction batch items: %w", err)
	}

	countRows, err := s.queries.CountExtractionBatchItemsByStatus(ctx, id)
	if err != nil {
		return nil, fmt.Errorf("count extraction batch items: %w", err)
	}

	itemCounts := make(map[string]int64, len(countRows))
	for _, c := range countRows {
		itemCounts[c.Status] = c.Count
	}

	items := make([]BatchItemView, 0, len(itemRows))
	for _, it := range itemRows {
		iv := BatchItemView{
			RepresentativeID: it.RepresentativeID.String,
			ReusedHash:       it.ReusedHash.String,
			BatchID:          it.BatchID,
			CustomID:         it.CustomID,
			JobID:            it.JobID,
			ContentHash:      it.ContentHash,
			Status:           it.Status,
		}
		if it.DocumentID.Valid {
			v := it.DocumentID.String
			iv.DocumentID = &v
		}
		if it.RevisionID.Valid {
			v := it.RevisionID.Int64
			iv.RevisionID = &v
		}
		if it.LastError.Valid {
			v := it.LastError.String
			iv.LastError = &v
		}
		if includeRequests && len(it.RequestBody) > 0 {
			iv.RequestBody = json.RawMessage(it.RequestBody)
		}
		items = append(items, iv)
	}

	bv := batchViewFromFields(
		b.ID, b.ProviderBatchID, b.InputFileID, b.OutputFileID,
		b.ProfileName, b.ProfileVersion, b.Model, b.Status, b.LastError,
		int64(len(items)), b.CreatedAt, b.UpdatedAt, b.ImportedAt,
	)
	return &BatchDetail{
		BatchView:  bv,
		ItemCounts: itemCounts,
		Items:      items,
	}, nil
}

func optionalText(s string) pgtype.Text {
	trimmed := strings.TrimSpace(s)
	if trimmed == "" {
		return pgtype.Text{}
	}
	return pgtype.Text{String: trimmed, Valid: true}
}

func jobViewFromFields(
	id int64,
	jobKind string,
	contentHash pgtype.Text,
	documentID pgtype.Text,
	revisionID pgtype.Int8,
	documentFactID pgtype.Int8,
	profileName string,
	profileVersion int32,
	status string,
	attempts int32,
	maxAttempts int32,
	lastError pgtype.Text,
	dedupeKey string,
	batchID pgtype.Int8,
	nextRunAt pgtype.Timestamptz,
	lockedUntil pgtype.Timestamptz,
	createdAt pgtype.Timestamptz,
	updatedAt pgtype.Timestamptz,
) JobView {
	jv := JobView{
		ID:             id,
		JobKind:        jobKind,
		ProfileName:    profileName,
		ProfileVersion: profileVersion,
		Status:         status,
		Attempts:       attempts,
		MaxAttempts:    maxAttempts,
		DedupeKey:      dedupeKey,
		NextRunAt:      nextRunAt.Time,
		CreatedAt:      createdAt.Time,
		UpdatedAt:      updatedAt.Time,
	}
	if contentHash.Valid {
		v := contentHash.String
		jv.ContentHash = &v
	}
	if documentID.Valid {
		v := documentID.String
		jv.DocumentID = &v
	}
	if revisionID.Valid {
		v := revisionID.Int64
		jv.RevisionID = &v
	}
	if documentFactID.Valid {
		v := documentFactID.Int64
		jv.DocumentFactID = &v
	}
	if lastError.Valid {
		v := lastError.String
		jv.LastError = &v
	}
	if batchID.Valid {
		v := batchID.Int64
		jv.BatchID = &v
	}
	if lockedUntil.Valid {
		t := lockedUntil.Time
		jv.LockedUntil = &t
	}
	return jv
}

func batchViewFromFields(
	id int64,
	providerBatchID pgtype.Text,
	inputFileID pgtype.Text,
	outputFileID pgtype.Text,
	profileName string,
	profileVersion int32,
	model string,
	status string,
	lastError pgtype.Text,
	itemCount int64,
	createdAt pgtype.Timestamptz,
	updatedAt pgtype.Timestamptz,
	importedAt pgtype.Timestamptz,
) BatchView {
	bv := BatchView{
		ID:             id,
		ProfileName:    profileName,
		ProfileVersion: profileVersion,
		Model:          model,
		Status:         status,
		ItemCount:      itemCount,
		CreatedAt:      createdAt.Time,
		UpdatedAt:      updatedAt.Time,
	}
	if providerBatchID.Valid {
		v := providerBatchID.String
		bv.ProviderBatchID = &v
	}
	if inputFileID.Valid {
		v := inputFileID.String
		bv.InputFileID = &v
	}
	if outputFileID.Valid {
		v := outputFileID.String
		bv.OutputFileID = &v
	}
	if lastError.Valid {
		v := lastError.String
		bv.LastError = &v
	}
	if importedAt.Valid {
		t := importedAt.Time
		bv.ImportedAt = &t
	}
	return bv
}
