package knowledge

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"

	"knowledge/backend/internal/db"
	"knowledge/backend/internal/llmclient"
)

// GLiNERExtractor abstracts sync extraction API calls for testability.
type GLiNERExtractor interface {
	ExtractGLiNER(
		ctx context.Context,
		text string,
		schema map[string]any,
		threshold float64,
		includeConfidence bool,
		includeSpans bool,
	) (map[string]any, error)
}

// ChatExtractor abstracts generic OpenAI-compatible /v1/chat/completions calls
// for GLiNER, LLM, and VLM extraction.
type ChatExtractor interface {
	ChatCompletions(ctx context.Context, reqBody map[string]any) (string, error)
	DefaultModel() string
}

// ExtractionWorker polls PostgreSQL extraction_jobs and runs sync extraction requests.
type ExtractionWorker struct {
	svc         *Service
	extractor   GLiNERExtractor
	logger      *slog.Logger
	metrics     WorkerMetrics
	pollEvery   time.Duration
	leaseEvery  time.Duration
	retryBase   time.Duration
	concurrency int
}

// NewExtractionWorker constructs a background worker for extraction_jobs.
func NewExtractionWorker(svc *Service, extractor GLiNERExtractor, logger *slog.Logger) *ExtractionWorker {
	if logger == nil {
		logger = slog.Default()
	}
	return &ExtractionWorker{
		svc:         svc,
		extractor:   extractor,
		logger:      logger,
		pollEvery:   1 * time.Second,
		leaseEvery:  60 * time.Second,
		retryBase:   2 * time.Second,
		concurrency: 1,
	}
}

// SetConcurrency sets the number of concurrent sync extraction loops (default 1).
func (w *ExtractionWorker) SetConcurrency(n int) {
	if n < 1 {
		n = 1
	}
	w.concurrency = n
}

// SetRetryBase overrides the base retry backoff duration (useful in tests).
func (w *ExtractionWorker) SetRetryBase(d time.Duration) {
	w.retryBase = d
}

// SetMetrics attaches an optional WorkerMetrics observer.
func (w *ExtractionWorker) SetMetrics(m WorkerMetrics) {
	w.metrics = m
}

// Run polls for pending jobs with the configured concurrency until ctx is cancelled.
func (w *ExtractionWorker) Run(ctx context.Context) {
	n := w.concurrency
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

func (w *ExtractionWorker) runLoop(ctx context.Context) {
	ticker := time.NewTicker(w.pollEvery)
	defer ticker.Stop()

	for {
		processed, err := w.ProcessOne(ctx)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			w.logger.Error("extraction worker step failed", "error", err)
		}
		if processed {
			continue
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}

// ProcessOne claims and processes a single pending (or lease-expired) extraction job.
// Returns (false, nil) when no claimable job exists.
func (w *ExtractionWorker) ProcessOne(ctx context.Context) (bool, error) {
	_, _ = w.svc.queries.FailExhaustedExpiredJobs(ctx)

	job, err := w.svc.queries.ClaimNextExtractionJob(ctx, w.leaseEvery.Seconds())
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return false, nil
		}
		if w.metrics != nil {
			w.metrics.IncWorkerError("sync_extract", "claim")
		}
		return false, fmt.Errorf("claim extraction job: %w", err)
	}

	started := time.Now()
	outcome, err := w.executeJob(ctx, job)
	duration := time.Since(started)
	if err != nil {
		if w.metrics != nil {
			w.metrics.IncWorkerError("sync_extract", "execute")
		}
		if isRetryableExtractionError(err) {
			delay := w.backoffDelay(job.Attempts)
			_ = w.svc.queries.RetryExtractionJob(ctx, db.RetryExtractionJobParams{
				ID:           job.ID,
				LastError:    pgtype.Text{String: err.Error(), Valid: true},
				DelaySeconds: delay.Seconds(),
			})
			if w.metrics != nil {
				w.metrics.ObserveWorkerJob("sync_extract", "retried", duration)
			}
			return true, err
		}
		_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
			ID:        job.ID,
			LastError: pgtype.Text{String: err.Error(), Valid: true},
		})
		if w.metrics != nil {
			w.metrics.ObserveWorkerJob("sync_extract", "failed", duration)
		}
		return true, err
	}
	if w.metrics != nil {
		w.metrics.ObserveWorkerJob("sync_extract", outcome, duration)
	}
	return true, nil
}

func (w *ExtractionWorker) backoffDelay(attempts int32) time.Duration {
	if attempts < 1 {
		attempts = 1
	}
	shift := min(attempts-1, 5)
	delay := w.retryBase * time.Duration(1<<shift)
	if delay > 60*time.Second {
		return 60 * time.Second
	}
	return delay
}

func isRetryableExtractionError(err error) bool {
	var apiErr *llmclient.APIError
	if errors.As(err, &apiErr) {
		return apiErr.IsRetryable()
	}
	// Non-API errors (network timeout, connection refused) are retryable.
	return !errors.Is(err, ErrInvalidInput)
}

func (w *ExtractionWorker) executeJob(ctx context.Context, job db.ClaimNextExtractionJobRow) (string, error) {
	if !job.ContentHash.Valid {
		return "", fmt.Errorf("%w: job missing content_hash", ErrInvalidInput)
	}
	content, err := w.svc.queries.GetContent(ctx, job.ContentHash.String)
	if err != nil {
		return "", fmt.Errorf("load content %s: %w", job.ContentHash.String, err)
	}
	profile, err := w.svc.queries.GetExtractionProfile(ctx, db.GetExtractionProfileParams{
		Name:    job.ProfileName,
		Version: job.ProfileVersion,
	})
	if err != nil {
		return "", fmt.Errorf("load profile %s@%d: %w", job.ProfileName, job.ProfileVersion, err)
	}

	cfg, err := ParseProfileConfig(profile.Config)
	if err != nil {
		return "", err
	}
	ext := cfg.NormalizedExtractor()

	var facts []FactInput
	switch ext {
	case ExtractorJSONRules:
		if content.Kind != string(ContentKindJSON) || len(content.JsonBody) == 0 {
			_ = w.svc.queries.UpsertContentExtraction(ctx, db.UpsertContentExtractionParams{
				ContentHash:    job.ContentHash.String,
				ProfileName:    job.ProfileName,
				ProfileVersion: job.ProfileVersion,
				FactCount:      0,
			})
			return "skipped", w.svc.queries.CompleteExtractionJob(ctx, job.ID)
		}
		facts, err = ExtractJSONRules(content.JsonBody, cfg.Rules)
		if err != nil {
			return "", err
		}

	case ExtractorGLiNER:
		if chat, ok := w.extractor.(ChatExtractor); ok {
			body, skip, err := BuildExtractionRequestBody(ctx, cfg, chat.DefaultModel(), content, nil)
			if err != nil {
				return "", err
			}
			if skip {
				_ = w.svc.queries.UpsertContentExtraction(ctx, db.UpsertContentExtractionParams{
					ContentHash:    job.ContentHash.String,
					ProfileName:    job.ProfileName,
					ProfileVersion: job.ProfileVersion,
					FactCount:      0,
				})
				return "skipped", w.svc.queries.CompleteExtractionJob(ctx, job.ID)
			}
			rawContent, err := chat.ChatCompletions(ctx, body)
			if err != nil {
				return "", err
			}
			facts, err = ParseExtractorOutput(ext, rawContent)
			if err != nil {
				return "", err
			}
		} else {
			if w.extractor == nil {
				return "", fmt.Errorf("%w: no extractor client configured", ErrInvalidInput)
			}
			text := extractTextForLLM(content)
			if text == "" {
				_ = w.svc.queries.UpsertContentExtraction(ctx, db.UpsertContentExtractionParams{
					ContentHash:    job.ContentHash.String,
					ProfileName:    job.ProfileName,
					ProfileVersion: job.ProfileVersion,
					FactCount:      0,
				})
				return "skipped", w.svc.queries.CompleteExtractionJob(ctx, job.ID)
			}
			raw, err := w.extractor.ExtractGLiNER(
				ctx,
				text,
				cfg.Schema,
				cfg.Threshold,
				cfg.IncludeConfidence,
				cfg.IncludeSpans,
			)
			if err != nil {
				return "", err
			}
			facts = ParseGLiNEROutput(raw)
		}

	case ExtractorLLM, ExtractorVLM:
		chat, ok := w.extractor.(ChatExtractor)
		if !ok {
			return "", fmt.Errorf("%w: extractor %q requires ChatExtractor client", ErrInvalidInput, ext)
		}
		inliner, _ := w.extractor.(ImageInliner)
		body, skip, err := BuildExtractionRequestBody(ctx, cfg, chat.DefaultModel(), content, inliner)
		if err != nil {
			return "", err
		}
		if skip {
			_ = w.svc.queries.UpsertContentExtraction(ctx, db.UpsertContentExtractionParams{
				ContentHash:    job.ContentHash.String,
				ProfileName:    job.ProfileName,
				ProfileVersion: job.ProfileVersion,
				FactCount:      0,
			})
			return "skipped", w.svc.queries.CompleteExtractionJob(ctx, job.ID)
		}
		rawContent, err := chat.ChatCompletions(ctx, body)
		if err != nil {
			return "", err
		}
		facts, err = ParseExtractorOutput(ext, rawContent)
		if err != nil {
			return "", err
		}

	default:
		return "", fmt.Errorf("%w: unsupported profile extractor %q", ErrInvalidInput, ext)
	}

	if cfg.RequireVerbatimExcerpt && (ext == ExtractorLLM || ext == ExtractorGLiNER) {
		facts = FilterVerbatimExcerptFacts(facts, extractTextForLLM(content))
	}

	// Broadcast to all currently active matching documents referencing content_hash
	// so content-deduplicated jobs fan out to every referencing document atomically.
	req := ApplyExtractionRequest{
		ContentHash:    job.ContentHash.String,
		ProfileName:    job.ProfileName,
		ProfileVersion: job.ProfileVersion,
		Facts:          facts,
	}

	res, err := w.svc.ApplyContentExtraction(ctx, req)
	if err != nil {
		return "", err
	}
	if res.Stale {
		return "stale", w.svc.queries.MarkExtractionJobStale(ctx, db.MarkExtractionJobStaleParams{
			ID:        job.ID,
			LastError: pgtype.Text{String: "content no longer in current revision", Valid: true},
		})
	}
	return "completed", w.svc.queries.CompleteExtractionJob(ctx, job.ID)
}

// ParseGLiNEROutput converts GLiNER2.5 JSON responses (entities, classifications, or structures)
// into normalized FactInput items.
func ParseGLiNEROutput(raw map[string]any) []FactInput {
	var out []FactInput
	if entities, ok := raw["entities"].(map[string]any); ok {
		for label, items := range entities {
			out = append(out, parseGLiNERItems(label, items)...)
		}
	}
	for k, v := range raw {
		if k == "entities" {
			continue
		}
		out = append(out, parseGLiNERItems(k, v)...)
	}
	return out
}

func parseGLiNERItems(factKey string, val any) []FactInput {
	var out []FactInput
	switch x := val.(type) {
	case string:
		out = append(out, buildGLiNERFact(factKey, x, 1.0))
	case []any:
		for _, item := range x {
			switch elem := item.(type) {
			case string:
				out = append(out, buildGLiNERFact(factKey, elem, 1.0))
			case map[string]any:
				text, _ := elem["text"].(string)
				if text == "" {
					text, _ = elem["label"].(string)
				}
				conf := 1.0
				if c, ok := elem["confidence"].(float64); ok && c > 0 {
					conf = c
				}
				if text != "" {
					out = append(out, buildGLiNERFact(factKey, text, conf))
				}
			}
		}
	case map[string]any:
		if label, ok := x["label"].(string); ok && label != "" {
			conf := 1.0
			if c, ok := x["confidence"].(float64); ok && c > 0 {
				conf = c
			}
			out = append(out, buildGLiNERFact(factKey, label, conf))
		}
	}
	return out
}

func buildGLiNERFact(factKey, text string, conf float64) FactInput {
	trimmed := strings.TrimSpace(text)
	if n, err := strconv.ParseFloat(trimmed, 64); err == nil {
		return FactInput{
			FactKey:    factKey,
			FactType:   FactTypeNumber,
			Polarity:   PolarityPositive,
			ValueNum:   &n,
			ValueText:  &trimmed,
			Confidence: conf,
			Extractor:  "gliner",
			Excerpt:    trimmed,
		}
	}
	return FactInput{
		FactKey:    factKey,
		FactType:   FactTypeStatement,
		Polarity:   PolarityPositive,
		ValueText:  &trimmed,
		Confidence: conf,
		Extractor:  "gliner",
		Excerpt:    trimmed,
	}
}
