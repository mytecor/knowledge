package knowledge

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5/pgtype"

	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

// MaxEmbeddingWorkerBatchSize bounds the number of embed_fact jobs claimed per
// DB batch. Cache hits are stored without calling /v1/embeddings; unique cache
// misses are chunked into llmclient.MaxEmbeddingBatchSize requests.
const MaxEmbeddingWorkerBatchSize int32 = 1024

// FactEmbedder abstracts POST /v1/embeddings calls for testability.
type FactEmbedder interface {
	CreateEmbeddings(ctx context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error)
}

// EmbeddingWorkerConfig controls batching, polling, concurrency, and retry cadence for EmbeddingWorker.
type EmbeddingWorkerConfig struct {
	Model            string
	Dims             int32
	BatchSize        int32
	Concurrency      int
	PollInterval     time.Duration
	BackfillInterval time.Duration
	LeaseEvery       time.Duration
	RetryBase        time.Duration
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

	backfillMu         sync.Mutex
	backfillCursorID   int64
	backfillNextAt     time.Time
	backfillFullScanAt time.Time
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
	if cfg.BatchSize > MaxEmbeddingWorkerBatchSize {
		cfg.BatchSize = MaxEmbeddingWorkerBatchSize
	}
	if cfg.Concurrency <= 0 {
		cfg.Concurrency = 1
	}
	if cfg.PollInterval <= 0 {
		cfg.PollInterval = 2 * time.Second
	}
	if cfg.BackfillInterval <= 0 {
		cfg.BackfillInterval = 10 * time.Minute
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

// FormatFactForEmbedding formats a fact for vector embedding.
// Statement facts are self-contained assertions embedded as bare value_text so
// scope/namespace keys do not add noise or fragment fact_embedding_cache.
// String facts keep "<fact_key>: <value_text>" so short attribute values retain key context.
func FormatFactForEmbedding(factType FactType, factKey, valueText string) string {
	val := strings.TrimSpace(valueText)
	if val == "" {
		return ""
	}
	if factType == FactTypeStatement {
		return val
	}
	key := strings.TrimSpace(factKey)
	if key == "" {
		return val
	}
	return key + ": " + val
}

func hashEmbeddingText(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
}

// Run loops ProcessBatch with the configured concurrency until ctx is cancelled.
func (w *EmbeddingWorker) Run(ctx context.Context) {
	n := w.cfg.Concurrency
	if n <= 1 {
		w.runLoop(ctx)
		return
	}
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			w.runLoop(ctx)
		}()
	}
	wg.Wait()
}

func (w *EmbeddingWorker) runLoop(ctx context.Context) {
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
		enqueued, err := w.tryEnqueueIdleBackfill(ctx)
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
		text := FormatFactForEmbedding(FactType(job.FactType.String), job.FactKey.String, job.ValueText.String)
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

	// Look up already-computed fact vectors in fact_embedding_cache (hash-only; no vector bytes transferred).
	cachedHashes := make(map[string]struct{}, len(uniqueHashes))
	if hitHashes, err := w.svc.queries.GetFactEmbeddingCacheHits(ctx, db.GetFactEmbeddingCacheHitsParams{
		Model:   w.cfg.Model,
		Dims:    w.cfg.Dims,
		Column3: uniqueHashes,
	}); err == nil {
		for _, th := range hitHashes {
			cachedHashes[th] = struct{}{}
		}
	}

	updatedByDoc := make(map[string][]int64)
	hitWrites := make([]factEmbeddingWrite, 0, len(liveItems))
	missGroups := make(map[string][]db.ClaimNextFactEmbeddingJobsRow)
	missOrder := make([]string, 0, len(uniqueHashes))
	missTextByHash := make(map[string]string)

	for _, item := range liveItems {
		if _, hit := cachedHashes[item.textHash]; hit {
			hitWrites = append(hitWrites, factEmbeddingWrite{
				job:      item.job,
				dims:     w.cfg.Dims,
				textHash: item.textHash,
			})
			continue
		}
		if _, seen := missGroups[item.textHash]; !seen {
			missOrder = append(missOrder, item.textHash)
			missTextByHash[item.textHash] = item.text
		}
		missGroups[item.textHash] = append(missGroups[item.textHash], item.job)
	}

	if len(hitWrites) > 0 {
		w.storeEmbeddingBatchTx(ctx, nil, hitWrites, updatedByDoc)
	}

	var batchErr error
	for start := 0; start < len(missOrder); start += llmclient.MaxEmbeddingBatchSize {
		end := min(start+llmclient.MaxEmbeddingBatchSize, len(missOrder))
		chunkHashes := missOrder[start:end]
		chunkTexts := make([]string, len(chunkHashes))
		for i, th := range chunkHashes {
			chunkTexts[i] = missTextByHash[th]
		}
		if err := w.embedAndStoreGroups(ctx, chunkHashes, chunkTexts, missGroups, updatedByDoc); err != nil && batchErr == nil {
			batchErr = err
		}
	}

	w.emitEmbeddingsUpdatedEvents(ctx, updatedByDoc)
	return len(jobs), batchErr
}

type factCacheWrite struct {
	textHash string
	dims     int32
	vecStr   string
}

type factEmbeddingWrite struct {
	job      db.ClaimNextFactEmbeddingJobsRow
	dims     int32
	textHash string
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

	cacheWrites := make([]factCacheWrite, 0, len(hashes))
	jobWrites := make([]factEmbeddingWrite, 0, len(hashes))
	for i, th := range hashes {
		vec := vectors[i]
		vecStr := FormatVector(vec)
		dims := int32(len(vec))
		cacheWrites = append(cacheWrites, factCacheWrite{
			textHash: th,
			dims:     dims,
			vecStr:   vecStr,
		})
		for _, job := range groups[th] {
			jobWrites = append(jobWrites, factEmbeddingWrite{
				job:      job,
				dims:     dims,
				textHash: th,
			})
		}
	}
	w.storeEmbeddingBatchTx(ctx, cacheWrites, jobWrites, updatedByDoc)
	if w.metrics != nil && len(hashes) > 0 {
		w.metrics.ObserveWorkerJob("embed_fact", "batch_embed", elapsed)
	}
	return nil
}

// storeEmbeddingBatchTx writes cache entries, fact embeddings, and job completions
// in a single transaction using canonical lock ordering to avoid deadlocks across
// concurrent embedding workers. If the batch transaction fails, it falls back to
// per-job storage so individual failures are cleanly retried or failed.
func (w *EmbeddingWorker) storeEmbeddingBatchTx(
	ctx context.Context,
	cacheWrites []factCacheWrite,
	jobWrites []factEmbeddingWrite,
	updatedByDoc map[string][]int64,
) {
	validWrites := make([]factEmbeddingWrite, 0, len(jobWrites))
	for _, item := range jobWrites {
		if !item.job.DocumentID.Valid {
			_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
				ID:        item.job.ID,
				LastError: pgtype.Text{String: "embed_fact job missing document_id", Valid: true},
			})
			if w.metrics != nil {
				w.metrics.ObserveWorkerJob("embed_fact", "failed", 0)
			}
			continue
		}
		validWrites = append(validWrites, item)
	}
	if len(cacheWrites) == 0 && len(validWrites) == 0 {
		return
	}

	slices.SortFunc(cacheWrites, func(a, b factCacheWrite) int {
		return cmp.Compare(a.textHash, b.textHash)
	})
	slices.SortFunc(validWrites, func(a, b factEmbeddingWrite) int {
		if c := cmp.Compare(a.job.DocumentFactID.Int64, b.job.DocumentFactID.Int64); c != 0 {
			return c
		}
		return cmp.Compare(a.job.ID, b.job.ID)
	})

	txErr := func() error {
		tx, err := w.svc.pool.Begin(ctx)
		if err != nil {
			return err
		}
		defer func() { _ = tx.Rollback(ctx) }()

		q := w.svc.queries.WithTx(tx)
		for _, cw := range cacheWrites {
			if err := q.UpsertFactEmbeddingCache(ctx, db.UpsertFactEmbeddingCacheParams{
				Model:    w.cfg.Model,
				Dims:     cw.dims,
				TextHash: cw.textHash,
				Column4:  cw.vecStr,
			}); err != nil {
				return err
			}
		}

		jobIDs := make([]int64, 0, len(validWrites))
		for _, item := range validWrites {
			if _, err := q.UpsertFactEmbedding(ctx, db.UpsertFactEmbeddingParams{
				DocumentID:     item.job.DocumentID,
				DocumentFactID: item.job.DocumentFactID,
				ContentHash:    item.job.ContentHash,
				Model:          w.cfg.Model,
				Dims:           item.dims,
				TextHash:       pgtype.Text{String: item.textHash, Valid: true},
			}); err != nil {
				return err
			}
			jobIDs = append(jobIDs, item.job.ID)
		}

		if len(jobIDs) > 0 {
			slices.Sort(jobIDs)
			if err := q.CompleteExtractionJobsBatch(ctx, jobIDs); err != nil {
				return err
			}
		}

		return tx.Commit(ctx)
	}()

	if txErr == nil {
		for _, item := range validWrites {
			updatedByDoc[item.job.DocumentID.String] = append(updatedByDoc[item.job.DocumentID.String], item.job.DocumentFactID.Int64)
			if w.metrics != nil {
				w.metrics.ObserveWorkerJob("embed_fact", "completed", 0)
			}
		}
		return
	}

	w.logger.Warn("embedding batch tx failed; falling back to per-job writes", "error", txErr, "jobs", len(validWrites))
	for _, cw := range cacheWrites {
		_ = w.svc.queries.UpsertFactEmbeddingCache(ctx, db.UpsertFactEmbeddingCacheParams{
			Model:    w.cfg.Model,
			Dims:     cw.dims,
			TextHash: cw.textHash,
			Column4:  cw.vecStr,
		})
	}
	for _, item := range validWrites {
		if storedFactID, ok := w.storeJobEmbeddingTextHash(ctx, item.job, item.dims, item.textHash); ok {
			updatedByDoc[item.job.DocumentID.String] = append(updatedByDoc[item.job.DocumentID.String], storedFactID)
		}
	}
}

func (w *EmbeddingWorker) storeJobEmbeddingTextHash(
	ctx context.Context,
	job db.ClaimNextFactEmbeddingJobsRow,
	dims int32,
	textHash string,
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
		TextHash:       pgtype.Text{String: textHash, Valid: true},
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

	params := make([]db.InsertKnowledgeEventParams, 0, len(docIDs))
	for _, docID := range docIDs {
		factIDs := updatedByDoc[docID]
		slices.Sort(factIDs)
		factIDs = slices.Compact(factIDs)
		payload, _ := json.Marshal(map[string]any{
			"model":    w.cfg.Model,
			"dims":     w.cfg.Dims,
			"fact_ids": factIDs,
		})
		params = append(params, db.InsertKnowledgeEventParams{
			EventType:  "embeddings.updated",
			DocumentID: docID,
			RevisionID: pgtype.Int8{},
			Payload:    payload,
		})
	}

	tx, err := w.svc.pool.Begin(ctx)
	if err == nil {
		q := w.svc.queries.WithTx(tx)
		allOK := true
		for _, p := range params {
			if _, insertErr := q.InsertKnowledgeEvent(ctx, p); insertErr != nil {
				allOK = false
				break
			}
		}
		if allOK {
			if commitErr := tx.Commit(ctx); commitErr == nil {
				return
			}
		}
		_ = tx.Rollback(ctx)
	}

	for _, p := range params {
		if _, err := w.svc.queries.InsertKnowledgeEvent(ctx, p); err != nil {
			w.logger.Warn("failed to insert embeddings.updated event", "document_id", p.DocumentID, "error", err)
		}
	}
}

func (w *EmbeddingWorker) tryEnqueueIdleBackfill(ctx context.Context) (int64, error) {
	// Single-flight: only one concurrent worker performs idle backfill at a time.
	if !w.backfillMu.TryLock() {
		return 0, nil
	}
	defer w.backfillMu.Unlock()

	now := time.Now()
	if !w.backfillNextAt.IsZero() && now.Before(w.backfillNextAt) {
		return 0, nil
	}

	const fullRescanInterval = 6 * time.Hour
	afterID := w.backfillCursorID
	if afterID > 0 && !w.backfillFullScanAt.IsZero() && !now.Before(w.backfillFullScanAt) {
		afterID = 0
	}

	// Snapshot max document_facts.id before scanning so rows committed concurrently
	// with higher IDs are never skipped when this scan finds 0 candidates.
	snapshotMaxID, err := w.svc.queries.GetMaxDocumentFactID(ctx)
	if err != nil {
		return 0, fmt.Errorf("get max document_fact id: %w", err)
	}
	if afterID > 0 && snapshotMaxID <= afterID {
		w.backfillNextAt = now.Add(w.cfg.BackfillInterval)
		return 0, nil
	}

	res, err := w.svc.queries.EnqueueIdleFactEmbeddingBackfill(ctx, db.EnqueueIdleFactEmbeddingBackfillParams{
		AfterID:   afterID,
		Model:     w.cfg.Model,
		Dims:      w.cfg.Dims,
		LimitRows: w.cfg.BatchSize,
	})
	if err != nil {
		return 0, err
	}

	if res.EnqueuedCount > 0 {
		if res.MaxFactID > w.backfillCursorID {
			w.backfillCursorID = res.MaxFactID
		}
		w.backfillNextAt = time.Time{}
		return res.EnqueuedCount, nil
	}

	if snapshotMaxID > w.backfillCursorID {
		w.backfillCursorID = snapshotMaxID
	}
	if afterID == 0 || w.backfillFullScanAt.IsZero() {
		w.backfillFullScanAt = now.Add(fullRescanInterval)
	}
	w.backfillNextAt = now.Add(w.cfg.BackfillInterval)
	return 0, nil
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
