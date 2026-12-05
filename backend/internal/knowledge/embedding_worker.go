package knowledge

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"slices"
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
// (with persistent fact_embedding_cache + intra-batch deduplication), emits
// embeddings.updated events per affected document, and performs idle background
// backfill for active statement/string facts missing embeddings.
type EmbeddingWorker struct {
	svc     *Service
	client  FactEmbedder
	logger  *slog.Logger
	metrics WorkerMetrics
	cfg     EmbeddingWorkerConfig
}

// SetMetrics attaches an optional WorkerMetrics observer.
func (w *EmbeddingWorker) SetMetrics(m WorkerMetrics) {
	w.metrics = m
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

func hashEmbeddingText(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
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

// ProcessBatch claims up to BatchSize pending embed_fact jobs, reuses cached vectors
// from fact_embedding_cache, deduplicates identical texts before calling /v1/embeddings,
// stores fact embeddings, and emits embeddings.updated events per affected document.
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
		if w.metrics != nil {
			w.metrics.IncWorkerError("embed_fact", "claim")
		}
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
			if w.metrics != nil {
				w.metrics.IncWorkerError("embed_fact", "backfill")
			}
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
			if w.metrics != nil {
				w.metrics.IncWorkerError("embed_fact", "claim")
			}
			return 0, fmt.Errorf("claim backfilled embed_fact jobs: %w", err)
		}
		if len(jobs) == 0 {
			return 0, nil
		}
	}

	type liveEmbedItem struct {
		job      db.ClaimNextFactEmbeddingJobsRow
		text     string
		textHash string
	}

	liveItems := make([]liveEmbedItem, 0, len(jobs))
	uniqueHashes := make([]string, 0, len(jobs))
	seenHash := make(map[string]struct{}, len(jobs))

	for _, job := range jobs {
		if !job.DocumentFactID.Valid || !job.FactKey.Valid || job.ValidTo.Valid || job.DeletedAt.Valid {
			_ = w.svc.queries.MarkExtractionJobStale(ctx, db.MarkExtractionJobStaleParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: "fact is closed or document deleted", Valid: true},
			})
			if w.metrics != nil {
				w.metrics.ObserveWorkerJob("embed_fact", "stale", 0)
			}
			continue
		}
		if !job.FactType.Valid || !IsEmbeddableFactType(FactType(job.FactType.String)) || !job.ValueText.Valid {
			_ = w.svc.queries.CompleteExtractionJob(ctx, job.ID)
			if w.metrics != nil {
				w.metrics.ObserveWorkerJob("embed_fact", "skipped", 0)
			}
			continue
		}
		text := FormatFactForEmbedding(job.FactKey.String, job.ValueText.String)
		if text == "" {
			_ = w.svc.queries.CompleteExtractionJob(ctx, job.ID)
			if w.metrics != nil {
				w.metrics.ObserveWorkerJob("embed_fact", "skipped", 0)
			}
			continue
		}
		th := hashEmbeddingText(text)
		liveItems = append(liveItems, liveEmbedItem{job: job, text: text, textHash: th})
		if _, ok := seenHash[th]; !ok {
			seenHash[th] = struct{}{}
			uniqueHashes = append(uniqueHashes, th)
		}
	}

	if len(liveItems) == 0 {
		return len(jobs), nil
	}

	// Look up already-computed fact vectors in fact_embedding_cache.
	cachedByHash := make(map[string]string, len(uniqueHashes))
	if cacheRows, err := w.svc.queries.GetFactEmbeddingCacheBatch(ctx, db.GetFactEmbeddingCacheBatchParams{
		Model:   w.cfg.Model,
		Dims:    w.cfg.Dims,
		Column3: uniqueHashes,
	}); err == nil {
		for _, cr := range cacheRows {
			cachedByHash[cr.TextHash] = cr.VectorText
		}
	}

	updatedByDoc := make(map[string][]int64)
	missGroups := make(map[string][]db.ClaimNextFactEmbeddingJobsRow)
	missOrder := make([]string, 0, len(uniqueHashes))
	missTextByHash := make(map[string]string)

	for _, item := range liveItems {
		if vecStr, hit := cachedByHash[item.textHash]; hit && vecStr != "" {
			if storedFactID, ok := w.storeJobEmbeddingVectorStr(ctx, item.job, w.cfg.Dims, vecStr); ok {
				updatedByDoc[item.job.DocumentID.String] = append(updatedByDoc[item.job.DocumentID.String], storedFactID)
			}
			continue
		}
		if _, seen := missGroups[item.textHash]; !seen {
			missOrder = append(missOrder, item.textHash)
			missTextByHash[item.textHash] = item.text
		}
		missGroups[item.textHash] = append(missGroups[item.textHash], item.job)
	}

	var batchErr error
	if len(missOrder) > 0 {
		missTexts := make([]string, len(missOrder))
		for i, th := range missOrder {
			missTexts[i] = missTextByHash[th]
		}
		batchErr = w.embedAndStoreGroups(ctx, missOrder, missTexts, missGroups, updatedByDoc)
	}

	w.emitEmbeddingsUpdatedEvents(ctx, updatedByDoc)
	return len(jobs), batchErr
}

func (w *EmbeddingWorker) embedAndStoreGroups(
	ctx context.Context,
	hashes []string,
	texts []string,
	groups map[string][]db.ClaimNextFactEmbeddingJobsRow,
	updatedByDoc map[string][]int64,
) error {
	started := time.Now()
	vectors, err := w.client.CreateEmbeddings(ctx, llmclient.EmbeddingsRequest{
		Model:      w.cfg.Model,
		Input:      texts,
		Dimensions: int(w.cfg.Dims),
		TaskType:   llmclient.TaskTypeRetrievalDocument,
		Truncate:   true,
	})
	elapsed := time.Since(started)
	if err != nil {
		if w.metrics != nil {
			w.metrics.IncWorkerError("embed_fact", "embed")
		}
		if isRetryableExtractionError(err) {
			for _, th := range hashes {
				for _, job := range groups[th] {
					delay := w.backoffDelay(job.Attempts)
					_ = w.svc.queries.RetryExtractionJob(ctx, db.RetryExtractionJobParams{
						ID:           job.ID,
						LastError:    pgtype.Text{String: err.Error(), Valid: true},
						DelaySeconds: delay.Seconds(),
					})
					if w.metrics != nil {
						w.metrics.ObserveWorkerJob("embed_fact", "retried", elapsed)
					}
				}
			}
			return err
		}

		// Non-retryable error on a multi-item batch: fall back to single-item calls
		// so one problematic fact does not fail the entire batch.
		if len(hashes) > 1 {
			var firstErr error
			for i, th := range hashes {
				if singleErr := w.embedAndStoreGroups(ctx, []string{th}, []string{texts[i]}, groups, updatedByDoc); singleErr != nil && firstErr == nil {
					firstErr = singleErr
				}
			}
			return firstErr
		}

		for _, job := range groups[hashes[0]] {
			_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
				ID:        job.ID,
				LastError: pgtype.Text{String: err.Error(), Valid: true},
			})
			if w.metrics != nil {
				w.metrics.ObserveWorkerJob("embed_fact", "failed", elapsed)
			}
		}
		return err
	}

	for i, th := range hashes {
		vec := vectors[i]
		vecStr := FormatVector(vec)
		dims := int32(len(vec))
		_ = w.svc.queries.UpsertFactEmbeddingCache(ctx, db.UpsertFactEmbeddingCacheParams{
			Model:    w.cfg.Model,
			Dims:     dims,
			TextHash: th,
			Column4:  vecStr,
		})
		for _, job := range groups[th] {
			if storedFactID, ok := w.storeJobEmbeddingVectorStr(ctx, job, dims, vecStr); ok {
				updatedByDoc[job.DocumentID.String] = append(updatedByDoc[job.DocumentID.String], storedFactID)
			}
		}
	}
	if w.metrics != nil && len(hashes) > 0 {
		w.metrics.ObserveWorkerJob("embed_fact", "batch_embed", elapsed)
	}
	return nil
}

func (w *EmbeddingWorker) storeJobEmbeddingVectorStr(
	ctx context.Context,
	job db.ClaimNextFactEmbeddingJobsRow,
	dims int32,
	vecStr string,
) (int64, bool) {
	docID := job.DocumentID
	if !docID.Valid {
		_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
			ID:        job.ID,
			LastError: pgtype.Text{String: "embed_fact job missing document_id", Valid: true},
		})
		if w.metrics != nil {
			w.metrics.ObserveWorkerJob("embed_fact", "failed", 0)
		}
		return 0, false
	}
	if _, err := w.svc.queries.UpsertFactEmbedding(ctx, db.UpsertFactEmbeddingParams{
		DocumentID:     docID,
		DocumentFactID: job.DocumentFactID,
		ContentHash:    job.ContentHash,
		Model:          w.cfg.Model,
		Dims:           dims,
		Column6:        vecStr,
	}); err != nil {
		delay := w.backoffDelay(job.Attempts)
		_ = w.svc.queries.RetryExtractionJob(ctx, db.RetryExtractionJobParams{
			ID:           job.ID,
			LastError:    pgtype.Text{String: err.Error(), Valid: true},
			DelaySeconds: delay.Seconds(),
		})
		if w.metrics != nil {
			w.metrics.ObserveWorkerJob("embed_fact", "retried", 0)
			w.metrics.IncWorkerError("embed_fact", "store")
		}
		return 0, false
	}
	_ = w.svc.queries.CompleteExtractionJob(ctx, job.ID)
	if w.metrics != nil {
		w.metrics.ObserveWorkerJob("embed_fact", "completed", 0)
	}
	return job.DocumentFactID.Int64, true
}

func (w *EmbeddingWorker) emitEmbeddingsUpdatedEvents(ctx context.Context, updatedByDoc map[string][]int64) {
	if len(updatedByDoc) == 0 {
		return
	}
	docIDs := make([]string, 0, len(updatedByDoc))
	for docID := range updatedByDoc {
		docIDs = append(docIDs, docID)
	}
	slices.Sort(docIDs)
	for _, docID := range docIDs {
		factIDs := updatedByDoc[docID]
		slices.Sort(factIDs)
		factIDs = slices.Compact(factIDs)
		payload, _ := json.Marshal(map[string]any{
			"model":    w.cfg.Model,
			"dims":     w.cfg.Dims,
			"fact_ids": factIDs,
		})
		if _, err := w.svc.queries.InsertKnowledgeEvent(ctx, db.InsertKnowledgeEventParams{
			EventType:  "embeddings.updated",
			DocumentID: docID,
			RevisionID: pgtype.Int8{},
			Payload:    payload,
		}); err != nil {
			w.logger.Warn("failed to insert embeddings.updated event", "document_id", docID, "error", err)
		}
	}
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
