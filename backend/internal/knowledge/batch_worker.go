package knowledge

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"

	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

// BatchClient abstracts the OpenAI-compatible Batch API for testability.
type BatchClient interface {
	PrepareBatch(ctx context.Context, model string) (llmclient.PreparedBatch, error)
	UploadBatchFile(ctx context.Context, workspaceID string, lines []llmclient.BatchRequestLine) (string, error)
	CreateBatch(ctx context.Context, idempotencyKey, inputFileID, endpoint string) (llmclient.BatchStatus, error)
	GetBatch(ctx context.Context, batchID string) (llmclient.BatchStatus, error)
	DownloadBatchOutput(ctx context.Context, fileID string) ([]llmclient.BatchOutputLine, error)
}

const defaultBatchBuildConcurrency = 24

// BatchWorkerConfig controls batch collection and polling cadence.
type BatchWorkerConfig struct {
	MinBatchSize      int32
	MaxBatchSize      int32
	MaxBatchWait      time.Duration
	MaxOpenBatches    int32
	OnlyExplicitBatch bool
	CollectInterval   time.Duration
	PollInterval      time.Duration
	RetryDelay        time.Duration
	BuildConcurrency  int
}

// BatchExtractionWorker collects pending extraction_jobs into durable extraction_batches,
// submits them via the Batch API, recovers from mid-submission crashes/504s,
// polls status, and imports results with late-result protection.
type BatchExtractionWorker struct {
	svc     *Service
	client  BatchClient
	logger  *slog.Logger
	metrics WorkerMetrics
	cfg     BatchWorkerConfig
}

// SetMetrics attaches an optional WorkerMetrics observer.
func (w *BatchExtractionWorker) SetMetrics(m WorkerMetrics) {
	w.metrics = m
}

// NewBatchExtractionWorker creates a new BatchExtractionWorker.
func NewBatchExtractionWorker(svc *Service, client BatchClient, logger *slog.Logger, cfg BatchWorkerConfig) *BatchExtractionWorker {
	if logger == nil {
		logger = slog.Default()
	}
	if cfg.MaxBatchSize <= 0 {
		cfg.MaxBatchSize = 100
	}
	if cfg.CollectInterval <= 0 {
		cfg.CollectInterval = 15 * time.Second
	}
	if cfg.PollInterval <= 0 {
		cfg.PollInterval = 10 * time.Second
	}
	if cfg.RetryDelay <= 0 {
		cfg.RetryDelay = 10 * time.Second
	}
	if cfg.BuildConcurrency <= 0 {
		cfg.BuildConcurrency = defaultBatchBuildConcurrency
	}
	return &BatchExtractionWorker{
		svc:    svc,
		client: client,
		logger: logger,
		cfg:    cfg,
	}
}

// Run loops collection and polling until ctx is cancelled.
func (w *BatchExtractionWorker) Run(ctx context.Context) {
	collectTicker := time.NewTicker(w.cfg.CollectInterval)
	pollTicker := time.NewTicker(w.cfg.PollInterval)
	defer collectTicker.Stop()
	defer pollTicker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-collectTicker.C:
			if _, err := w.CollectOnce(ctx); err != nil && ctx.Err() == nil {
				if w.metrics != nil {
					w.metrics.IncWorkerError("batch_extract", "collect")
				}
				w.logger.Error("batch collect failed", "error", err)
			}
		case <-pollTicker.C:
			if _, err := w.PollOnce(ctx); err != nil && ctx.Err() == nil {
				if w.metrics != nil {
					w.metrics.IncWorkerError("batch_extract", "poll")
				}
				w.logger.Error("batch poll failed", "error", err)
			}
		}
	}
}

// Leave at least one FIFO slot when possible, including for small batches.
func recentShare(cfg ProfileConfig, size int32) int32 {
	if !cfg.PreferNewDocuments {
		return 0
	}
	return max(1, size-max(1, size/5))
}

// CollectOnce groups ready pending extraction_jobs by profile into durable extraction_batches
// and advances each new batch through prepare -> upload -> submit.
func (w *BatchExtractionWorker) CollectOnce(ctx context.Context) (int, error) {
	profiles, err := w.svc.queries.ListPendingBatchProfileStats(ctx, w.cfg.OnlyExplicitBatch)
	if err != nil {
		return 0, fmt.Errorf("list pending batch profiles: %w", err)
	}

	var openCount int32
	if w.cfg.MaxOpenBatches > 0 {
		openCount, err = w.svc.queries.CountOpenExtractionBatches(ctx)
		if err != nil {
			return 0, fmt.Errorf("count open extraction batches: %w", err)
		}
	}

	created := 0
	for _, p := range profiles {
		profile, err := w.svc.queries.GetExtractionProfile(ctx, db.GetExtractionProfileParams{
			Name:    p.ProfileName,
			Version: p.ProfileVersion,
		})
		if err != nil {
			return created, fmt.Errorf("load profile %s@%d: %w", p.ProfileName, p.ProfileVersion, err)
		}
		cfg, err := ParseProfileConfig(profile.Config)
		if err != nil {
			return created, fmt.Errorf("parse profile config: %w", err)
		}

		// Deterministic json_rules jobs always run locally without counting against LLM batch limits.
		if cfg.NormalizedExtractor() == ExtractorJSONRules {
			if err := w.runLocalJSONRulesJobs(ctx, p.ProfileName, p.ProfileVersion, cfg); err != nil {
				return created, err
			}
			continue
		}

		if w.cfg.MaxOpenBatches > 0 && openCount >= w.cfg.MaxOpenBatches {
			continue
		}
		if w.cfg.MinBatchSize > 1 && p.PendingCount < w.cfg.MinBatchSize {
			waitReady := w.cfg.MaxBatchWait > 0 && p.OldestCreatedAt.Valid && time.Since(p.OldestCreatedAt.Time) >= w.cfg.MaxBatchWait
			if !waitReady {
				continue
			}
		}

		batch, ok, err := w.collectProfileBatch(ctx, p.ProfileName, p.ProfileVersion, cfg)
		if err != nil {
			return created, err
		}
		if !ok {
			continue
		}
		created++
		openCount++
		if err := w.advanceBatch(ctx, batch); err != nil {
			// Batch is already durably persisted in PostgreSQL; PollOnce will recover it.
			return created, err
		}
	}
	return created, nil
}

// PollOnce advances any incomplete batches (recovering from crashes/timeouts during submission),
// polls in-progress batches, and imports completed outputs.
func (w *BatchExtractionWorker) PollOnce(ctx context.Context) (int, error) {
	batches, err := w.svc.queries.ListOpenExtractionBatches(ctx, 50)
	if err != nil {
		return 0, fmt.Errorf("list open extraction batches: %w", err)
	}
	var failures []error
	for i, b := range batches {
		if err := ctx.Err(); err != nil {
			return i, err
		}
		var err error
		switch b.Status {
		case "collecting", "prepared", "uploaded":
			err = w.advanceBatch(ctx, b)
		case "submitted", "in_progress":
			err = w.pollSubmittedBatch(ctx, b)
		case "completed":
			err = w.importBatch(ctx, b, b.OutputFileID.String)
		case "failed", "expired", "cancelled":
			// A crash may have interrupted requeue after saving the terminal status.
			err = w.requeueFailedBatch(ctx, b, b.LastError.String)
		}
		if err != nil {
			failures = append(failures, fmt.Errorf("batch %d: %w", b.ID, err))
		}
	}
	return len(batches), errors.Join(failures...)
}

func (w *BatchExtractionWorker) collectProfileBatch(ctx context.Context, profileName string, profileVersion int32, cfg ProfileConfig) (db.ExtractionBatch, bool, error) {
	defaultModel := ""
	if dm, ok := w.client.(interface{ DefaultModel() string }); ok {
		defaultModel = strings.TrimSpace(dm.DefaultModel())
	}
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		model = defaultModel
	}
	inliner, _ := w.client.(ImageInliner)

	tx, err := w.svc.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return db.ExtractionBatch{}, false, fmt.Errorf("begin batch collect tx: %w", err)
	}
	defer tx.Rollback(ctx)
	q := w.svc.queries.WithTx(tx)

	batch, err := q.CreateExtractionBatch(ctx, db.CreateExtractionBatchParams{
		ProfileName:    profileName,
		ProfileVersion: profileVersion,
		Model:          model,
	})
	if err != nil {
		return db.ExtractionBatch{}, false, fmt.Errorf("create extraction batch: %w", err)
	}

	jobs, err := q.ClaimBatchCandidateJobs(ctx, db.ClaimBatchCandidateJobsParams{
		ProfileName:    profileName,
		ProfileVersion: profileVersion,
		BatchSize:      w.cfg.MaxBatchSize,
		RecentLimit:    recentShare(cfg, w.cfg.MaxBatchSize),
		BatchID:        pgtype.Int8{Int64: batch.ID, Valid: true},
	})
	if err != nil {
		return db.ExtractionBatch{}, false, fmt.Errorf("claim batch candidate jobs: %w", err)
	}
	if len(jobs) == 0 {
		return db.ExtractionBatch{}, false, nil
	}

	type preparedJob struct {
		job     db.ClaimBatchCandidateJobsRow
		content db.Content
		hasHash bool
	}
	prepared := make([]preparedJob, len(jobs))
	buildIndices := make([]int, 0, len(jobs))
	for i, job := range jobs {
		prepared[i].job = job
		if !job.ContentHash.Valid {
			continue
		}
		content, err := q.GetContent(ctx, job.ContentHash.String)
		if err != nil {
			return db.ExtractionBatch{}, false, fmt.Errorf("load content %s: %w", job.ContentHash.String, err)
		}
		prepared[i].content = content
		prepared[i].hasHash = true
		buildIndices = append(buildIndices, i)
	}

	type builtItem struct {
		rawBody    []byte
		skip       bool
		buildErr   error
		marshalErr error
	}
	built := make([]builtItem, len(jobs))

	if len(buildIndices) > 0 {
		workers := min(w.cfg.BuildConcurrency, len(buildIndices))
		if workers < 1 {
			workers = 1
		}
		indexCh := make(chan int, len(buildIndices))
		for _, idx := range buildIndices {
			indexCh <- idx
		}
		close(indexCh)

		var wg sync.WaitGroup
		for range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for idx := range indexCh {
					body, skip, err := BuildExtractionRequestBody(ctx, cfg.ForAttempt(prepared[idx].job.Attempts), defaultModel, prepared[idx].content, inliner)
					if err != nil {
						built[idx].buildErr = err
						continue
					}
					if skip {
						built[idx].skip = true
						continue
					}
					rawBody, err := json.Marshal(body)
					if err != nil {
						built[idx].marshalErr = err
						continue
					}
					built[idx].rawBody = rawBody
				}
			}()
		}
		wg.Wait()
	}

	itemCount := 0
	for i, p := range prepared {
		job := p.job
		if !p.hasHash {
			_ = q.FailExtractionJob(ctx, db.FailExtractionJobParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: "job missing content_hash", Valid: true},
			})
			continue
		}

		res := built[i]
		if res.buildErr != nil {
			if isRetryableExtractionError(res.buildErr) {
				_ = q.RetryExtractionJob(ctx, db.RetryExtractionJobParams{
					ID:           job.ID,
					LastError:    pgtype.Text{String: res.buildErr.Error(), Valid: true},
					DelaySeconds: w.cfg.RetryDelay.Seconds(),
				})
			} else {
				_ = q.FailExtractionJob(ctx, db.FailExtractionJobParams{
					ID:        job.ID,
					LastError: pgtype.Text{String: res.buildErr.Error(), Valid: true},
				})
			}
			continue
		}
		if res.skip {
			_ = q.UpsertContentExtraction(ctx, db.UpsertContentExtractionParams{
				ContentHash:    job.ContentHash.String,
				ProfileName:    profileName,
				ProfileVersion: profileVersion,
				FactCount:      0,
			})
			_ = q.CompleteExtractionJob(ctx, job.ID)
			continue
		}
		if res.marshalErr != nil {
			return db.ExtractionBatch{}, false, fmt.Errorf("marshal batch item body: %w", res.marshalErr)
		}

		itemCount++
		customID := strconv.Itoa(itemCount)
		if err := q.InsertExtractionBatchItem(ctx, db.InsertExtractionBatchItemParams{
			BatchID:     batch.ID,
			CustomID:    customID,
			JobID:       job.ID,
			ContentHash: job.ContentHash.String,
			DocumentID:  job.DocumentID,
			RevisionID:  job.RevisionID,
			RequestBody: res.rawBody,
		}); err != nil {
			return db.ExtractionBatch{}, false, fmt.Errorf("insert extraction batch item: %w", err)
		}
	}

	if itemCount == 0 {
		// Keep local job outcomes but never submit an empty batch.
		if err := closeEmptyBatch(ctx, q, batch.ID); err != nil {
			return db.ExtractionBatch{}, false, err
		}
		if err := tx.Commit(ctx); err != nil {
			return db.ExtractionBatch{}, false, fmt.Errorf("commit empty batch collect tx: %w", err)
		}
		return db.ExtractionBatch{}, false, nil
	}
	if err := tx.Commit(ctx); err != nil {
		return db.ExtractionBatch{}, false, fmt.Errorf("commit batch collect tx: %w", err)
	}
	return batch, true, nil
}

func (w *BatchExtractionWorker) runLocalJSONRulesJobs(ctx context.Context, profileName string, profileVersion int32, cfg ProfileConfig) error {
	jobs, err := w.svc.queries.ClaimBatchCandidateJobs(ctx, db.ClaimBatchCandidateJobsParams{
		ProfileName:    profileName,
		ProfileVersion: profileVersion,
		BatchSize:      w.cfg.MaxBatchSize,
		RecentLimit:    recentShare(cfg, w.cfg.MaxBatchSize),
		BatchID:        pgtype.Int8{},
	})
	if err != nil {
		return fmt.Errorf("claim json_rules jobs: %w", err)
	}
	for _, job := range jobs {
		if !job.ContentHash.Valid {
			_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: "job missing content_hash", Valid: true},
			})
			continue
		}
		content, err := w.svc.queries.GetContent(ctx, job.ContentHash.String)
		if err != nil {
			_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: err.Error(), Valid: true},
			})
			continue
		}
		if content.Kind != string(ContentKindJSON) || len(content.JsonBody) == 0 {
			_ = w.svc.queries.UpsertContentExtraction(ctx, db.UpsertContentExtractionParams{
				ContentHash:    job.ContentHash.String,
				ProfileName:    profileName,
				ProfileVersion: profileVersion,
				FactCount:      0,
			})
			_ = w.svc.queries.CompleteExtractionJob(ctx, job.ID)
			continue
		}
		facts, err := ExtractJSONRules(content.JsonBody, cfg.Rules)
		if err != nil {
			_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: err.Error(), Valid: true},
			})
			continue
		}
		req := ApplyExtractionRequest{
			ContentHash:    job.ContentHash.String,
			ProfileName:    profileName,
			ProfileVersion: profileVersion,
			Facts:          facts,
		}
		res, err := w.svc.ApplyContentExtraction(ctx, req)
		if err != nil {
			_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: err.Error(), Valid: true},
			})
			continue
		}
		if res.Stale {
			_ = w.svc.queries.MarkExtractionJobStale(ctx, db.MarkExtractionJobStaleParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: "content no longer in current revision", Valid: true},
			})
			continue
		}
		_ = w.svc.queries.CompleteExtractionJob(ctx, job.ID)
	}
	return nil
}

func closeEmptyBatch(ctx context.Context, q *db.Queries, id int64) error {
	return q.MarkExtractionBatchImported(ctx, db.MarkExtractionBatchImportedParams{
		ID: id, Status: "failed", LastError: pgtype.Text{String: "no batch items to submit", Valid: true},
	})
}

// advanceBatch drives a persisted batch through collecting -> prepared -> uploaded -> submitted.
// Safe to re-run after crashes or 504 timeouts at any step.
func (w *BatchExtractionWorker) advanceBatch(ctx context.Context, b db.ExtractionBatch) error {
	// Step 1: Prepare workspace ID & resolved model.
	if b.Status == "collecting" {
		prep, err := w.client.PrepareBatch(ctx, b.Model)
		if err != nil {
			return fmt.Errorf("prepare batch %d: %w", b.ID, err)
		}
		changed, err := w.svc.queries.UpdateExtractionBatchPrepared(ctx, db.UpdateExtractionBatchPreparedParams{
			ID:              b.ID,
			ProviderBatchID: pgtype.Text{String: prep.ID, Valid: true},
			Model:           prep.Model,
		})
		if err != nil {
			return fmt.Errorf("save prepared batch %d: %w", b.ID, err)
		}
		if changed == 0 {
			return nil // Another collector has already saved its plan.
		}
		b.ProviderBatchID = pgtype.Text{String: prep.ID, Valid: true}
		b.Model = prep.Model
		b.Status = "prepared"
	}

	// Step 2: Upload JSONL input file.
	if b.Status == "prepared" {
		items, err := w.svc.queries.ListExtractionBatchItems(ctx, b.ID)
		if err != nil {
			return fmt.Errorf("list items for batch %d: %w", b.ID, err)
		}
		if len(items) == 0 {
			return closeEmptyBatch(ctx, w.svc.queries, b.ID)
		}
		lines := make([]llmclient.BatchRequestLine, 0, len(items))
		for _, item := range items {
			if item.Status != "pending" || item.RepresentativeID.Valid {
				continue
			}
			if item.ReusedHash.Valid {
				if err := w.applyCachedImage(ctx, b, item); err != nil {
					return fmt.Errorf("apply cached image in batch %d: %w", b.ID, err)
				}
				continue
			}
			var body map[string]any
			if err := json.Unmarshal(item.RequestBody, &body); err != nil {
				return fmt.Errorf("unmarshal request body for batch %d item %s: %w", b.ID, item.CustomID, err)
			}
			body["model"] = b.Model
			lines = append(lines, llmclient.BatchRequestLine{
				CustomID: item.CustomID,
				Method:   http.MethodPost,
				URL:      "/v1/chat/completions",
				Body:     body,
			})
		}
		if len(lines) == 0 {
			return w.svc.queries.MarkExtractionBatchImported(ctx, db.MarkExtractionBatchImportedParams{ID: b.ID, Status: "imported"})
		}
		fileID, err := w.client.UploadBatchFile(ctx, b.ProviderBatchID.String, lines)
		if err != nil {
			return fmt.Errorf("upload file for batch %d: %w", b.ID, err)
		}
		if err := w.svc.queries.UpdateExtractionBatchUploaded(ctx, db.UpdateExtractionBatchUploadedParams{
			ID:          b.ID,
			InputFileID: pgtype.Text{String: fileID, Valid: true},
		}); err != nil {
			return fmt.Errorf("save uploaded batch %d: %w", b.ID, err)
		}
		b.InputFileID = pgtype.Text{String: fileID, Valid: true}
		b.Status = "uploaded"
	}

	// Step 3: Submit batch (with 504-recovery check via GetBatch first).
	if b.Status == "uploaded" {
		if b.ProviderBatchID.Valid && b.ProviderBatchID.String != "" {
			if existing, err := w.client.GetBatch(ctx, b.ProviderBatchID.String); err == nil && existing.ID != "" {
				return w.recordSubmittedAndHandle(ctx, b, existing)
			} else if err != nil {
				var apiErr *llmclient.APIError
				if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusNotFound {
					return fmt.Errorf("check existing batch %s: %w", b.ProviderBatchID.String, err)
				}
			}
		}

		st, err := w.client.CreateBatch(ctx, b.ProviderBatchID.String, b.InputFileID.String, "/v1/chat/completions")
		if err != nil {
			return fmt.Errorf("create batch %d: %w", b.ID, err)
		}
		return w.recordSubmittedAndHandle(ctx, b, st)
	}
	return nil
}

func (w *BatchExtractionWorker) recordSubmittedAndHandle(ctx context.Context, b db.ExtractionBatch, st llmclient.BatchStatus) error {
	status := normalizeBatchStatus(st.Status)
	if err := w.svc.queries.UpdateExtractionBatchSubmitted(ctx, db.UpdateExtractionBatchSubmittedParams{
		ID:              b.ID,
		ProviderBatchID: pgtype.Text{String: st.ID, Valid: st.ID != ""},
		Status:          status,
	}); err != nil {
		return fmt.Errorf("save submitted batch %d: %w", b.ID, err)
	}
	b.ProviderBatchID = pgtype.Text{String: st.ID, Valid: st.ID != ""}
	b.Status = status
	if status == "completed" {
		return w.importBatch(ctx, b, st.OutputFileID)
	}
	if status == "failed" || status == "expired" || status == "cancelled" {
		return w.requeueFailedBatch(ctx, b, fmt.Sprintf("provider batch %s", status))
	}
	return nil
}

func (w *BatchExtractionWorker) pollSubmittedBatch(ctx context.Context, b db.ExtractionBatch) error {
	st, err := w.client.GetBatch(ctx, b.ProviderBatchID.String)
	if err != nil {
		return fmt.Errorf("get batch %s: %w", b.ProviderBatchID.String, err)
	}
	status := normalizeBatchStatus(st.Status)
	switch status {
	case "completed":
		return w.importBatch(ctx, b, st.OutputFileID)
	case "failed", "expired", "cancelled":
		b.Status = status
		return w.requeueFailedBatch(ctx, b, fmt.Sprintf("provider batch %s", status))
	default:
		return w.svc.queries.UpdateExtractionBatchStatus(ctx, db.UpdateExtractionBatchStatusParams{
			ID:        b.ID,
			Status:    status,
			Column3:   st.OutputFileID,
			LastError: pgtype.Text{},
		})
	}
}

func (w *BatchExtractionWorker) importBatch(ctx context.Context, b db.ExtractionBatch, outputFileID string) error {
	if outputFileID == "" {
		return w.requeueFailedBatch(ctx, b, "completed batch missing output_file_id")
	}
	lines, err := w.client.DownloadBatchOutput(ctx, outputFileID)
	if err != nil {
		return fmt.Errorf("download output for batch %d: %w", b.ID, err)
	}
	byCustomID := make(map[string]llmclient.BatchOutputLine, len(lines))
	for _, line := range lines {
		byCustomID[line.CustomID] = line
	}

	items, err := w.svc.queries.ListExtractionBatchItems(ctx, b.ID)
	if err != nil {
		return fmt.Errorf("list items for import batch %d: %w", b.ID, err)
	}

	profile, err := w.svc.queries.GetExtractionProfile(ctx, db.GetExtractionProfileParams{
		Name: b.ProfileName, Version: b.ProfileVersion,
	})
	if err != nil {
		return fmt.Errorf("load profile for batch %d: %w", b.ID, err)
	}
	profileCfg, err := ParseProfileConfig(profile.Config)
	if err != nil {
		return fmt.Errorf("parse profile for batch %d: %w", b.ID, err)
	}

	for _, item := range items {
		if item.Status != "pending" {
			continue
		}
		id := item.CustomID
		if item.RepresentativeID.Valid {
			id = item.RepresentativeID.String
		}
		line, ok := byCustomID[id]
		if !ok {
			w.failOrRetryItem(ctx, b.ID, item, "missing item in batch output")
			continue
		}
		if !line.OK() {
			msg := line.ErrorCode
			if line.ErrorMessage != "" {
				msg += ": " + line.ErrorMessage
			}
			if msg == "" {
				msg = fmt.Sprintf("status %d", line.StatusCode)
			}
			w.failOrRetryItem(ctx, b.ID, item, msg)
			continue
		}

		var source string
		if profileCfg.RequireVerbatimExcerpt && profileCfg.NormalizedExtractor() == ExtractorLLM {
			content, contentErr := w.svc.queries.GetContent(ctx, item.ContentHash)
			if contentErr != nil {
				w.failOrRetryItem(ctx, b.ID, item, "load excerpt source: "+contentErr.Error())
				continue
			}
			source = extractTextForLLM(content)
		}
		facts, err := ParseProfileOutput(profileCfg, line.Content, source)
		if err != nil {
			w.failOrRetryItem(ctx, b.ID, item, err.Error())
			continue
		}
		req := ApplyExtractionRequest{
			ContentHash:    item.ContentHash,
			ProfileName:    b.ProfileName,
			ProfileVersion: b.ProfileVersion,
			Facts:          facts,
		}

		res, err := w.svc.ApplyContentExtraction(ctx, req)
		if err != nil {
			w.failOrRetryItem(ctx, b.ID, item, err.Error())
			continue
		}
		if res.Stale {
			_ = w.svc.queries.UpdateExtractionBatchItemStatus(ctx, db.UpdateExtractionBatchItemStatusParams{
				BatchID:   b.ID,
				CustomID:  item.CustomID,
				Status:    "stale",
				LastError: pgtype.Text{String: "content no longer in current revision", Valid: true},
			})
			_ = w.svc.queries.MarkExtractionJobStale(ctx, db.MarkExtractionJobStaleParams{
				ID:        item.JobID,
				LastError: pgtype.Text{String: "content no longer in current revision", Valid: true},
			})
			if w.metrics != nil {
				w.metrics.ObserveWorkerJob("batch_extract", "stale", 0)
			}
			continue
		}

		_ = w.svc.queries.UpdateExtractionBatchItemStatus(ctx, db.UpdateExtractionBatchItemStatusParams{
			BatchID:  b.ID,
			CustomID: item.CustomID,
			Status:   "completed",
		})
		_ = w.svc.queries.CompleteExtractionJob(ctx, item.JobID)
		if w.metrics != nil {
			w.metrics.ObserveWorkerJob("batch_extract", "completed", 0)
		}
	}

	return w.svc.queries.MarkExtractionBatchImported(ctx, db.MarkExtractionBatchImportedParams{
		ID:      b.ID,
		Status:  "imported",
		Column3: outputFileID,
	})
}

func (w *BatchExtractionWorker) failOrRetryItem(ctx context.Context, batchID int64, item db.ExtractionBatchItem, reason string) {
	_ = w.svc.queries.UpdateExtractionBatchItemStatus(ctx, db.UpdateExtractionBatchItemStatusParams{
		BatchID:   batchID,
		CustomID:  item.CustomID,
		Status:    "failed",
		LastError: pgtype.Text{String: reason, Valid: true},
	})
	_ = w.svc.queries.RetryExtractionJob(ctx, db.RetryExtractionJobParams{
		ID:           item.JobID,
		LastError:    pgtype.Text{String: reason, Valid: true},
		DelaySeconds: w.cfg.RetryDelay.Seconds(),
	})
	if w.metrics != nil {
		w.metrics.ObserveWorkerJob("batch_extract", "retried", 0)
		w.metrics.IncWorkerError("batch_extract", "import")
	}
}

func (w *BatchExtractionWorker) requeueFailedBatch(ctx context.Context, b db.ExtractionBatch, reason string) error {
	// On recovery, never retry a job already moved to another batch.
	n, err := w.svc.queries.RetryFailedBatchJobs(ctx, db.RetryFailedBatchJobsParams{
		ID: b.ID, Reason: reason, DelaySeconds: w.cfg.RetryDelay.Seconds(),
	})
	if err != nil {
		return err
	}
	if w.metrics != nil {
		for range n {
			w.metrics.ObserveWorkerJob("batch_extract", "retried", 0)
			w.metrics.IncWorkerError("batch_extract", "import")
		}
	}
	return w.svc.queries.MarkExtractionBatchImported(ctx, db.MarkExtractionBatchImportedParams{
		ID:        b.ID,
		Status:    b.Status,
		Column3:   b.OutputFileID.String,
		LastError: pgtype.Text{String: reason, Valid: true},
	})
}

func normalizeBatchStatus(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "completed":
		return "completed"
	case "failed":
		return "failed"
	case "expired":
		return "expired"
	case "cancelled", "canceled":
		return "cancelled"
	default:
		return "in_progress"
	}
}
