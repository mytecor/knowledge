package knowledge

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strconv"
	"strings"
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

// GLiNERProfileConfig is the expected JSON config inside extraction_profiles.config
// for profiles that use GLiNER or chat completions via an OpenAI-compatible API.
type GLiNERProfileConfig struct {
	Extractor         string         `json:"extractor"` // "gliner" (default) or "llm"
	Model             string         `json:"model,omitempty"`
	SystemPrompt      string         `json:"system_prompt,omitempty"`
	Schema            map[string]any `json:"schema,omitempty"`
	Threshold         float64        `json:"threshold,omitempty"`
	IncludeConfidence bool           `json:"include_confidence,omitempty"`
	IncludeSpans      bool           `json:"include_spans,omitempty"`
}

// ExtractionWorker polls PostgreSQL extraction_jobs and runs sync extraction requests.
type ExtractionWorker struct {
	svc        *Service
	extractor  GLiNERExtractor
	logger     *slog.Logger
	pollEvery  time.Duration
	leaseEvery time.Duration
	retryBase  time.Duration
}

// NewExtractionWorker constructs a background worker for extraction_jobs.
func NewExtractionWorker(svc *Service, extractor GLiNERExtractor, logger *slog.Logger) *ExtractionWorker {
	if logger == nil {
		logger = slog.Default()
	}
	return &ExtractionWorker{
		svc:        svc,
		extractor:  extractor,
		logger:     logger,
		pollEvery:  1 * time.Second,
		leaseEvery: 60 * time.Second,
		retryBase:  2 * time.Second,
	}
}

// SetRetryBase overrides the base retry backoff duration (useful in tests).
func (w *ExtractionWorker) SetRetryBase(d time.Duration) {
	w.retryBase = d
}

// Run polls for pending jobs until ctx is cancelled.
func (w *ExtractionWorker) Run(ctx context.Context) {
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
		return false, fmt.Errorf("claim extraction job: %w", err)
	}

	if err := w.executeJob(ctx, job); err != nil {
		if isRetryableExtractionError(err) {
			delay := w.backoffDelay(job.Attempts)
			_ = w.svc.queries.RetryExtractionJob(ctx, db.RetryExtractionJobParams{
				ID:           job.ID,
				LastError:    pgtype.Text{String: err.Error(), Valid: true},
				DelaySeconds: delay.Seconds(),
			})
			return true, err
		}
		_ = w.svc.queries.FailExtractionJob(ctx, db.FailExtractionJobParams{
			ID:        job.ID,
			LastError: pgtype.Text{String: err.Error(), Valid: true},
		})
		return true, err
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

func (w *ExtractionWorker) executeJob(ctx context.Context, job db.ClaimNextExtractionJobRow) error {
	if !job.ContentHash.Valid {
		return errors.New("job missing content_hash")
	}
	content, err := w.svc.queries.GetContent(ctx, job.ContentHash.String)
	if err != nil {
		return fmt.Errorf("load content %s: %w", job.ContentHash.String, err)
	}
	profile, err := w.svc.queries.GetExtractionProfile(ctx, db.GetExtractionProfileParams{
		Name:    job.ProfileName,
		Version: job.ProfileVersion,
	})
	if err != nil {
		return fmt.Errorf("load profile %s@%d: %w", job.ProfileName, job.ProfileVersion, err)
	}

	var cfg GLiNERProfileConfig
	if err := json.Unmarshal(profile.Config, &cfg); err != nil {
		return fmt.Errorf("parse profile config: %w", err)
	}
	if cfg.Extractor != "" && cfg.Extractor != "gliner" {
		return fmt.Errorf("unsupported profile extractor %q", cfg.Extractor)
	}
	if !content.TextBody.Valid || strings.TrimSpace(content.TextBody.String) == "" {
		// Nothing to extract for non-text content in GLiNER; mark complete.
		return w.svc.queries.CompleteExtractionJob(ctx, job.ID)
	}

	raw, err := w.extractor.ExtractGLiNER(
		ctx,
		content.TextBody.String,
		cfg.Schema,
		cfg.Threshold,
		cfg.IncludeConfidence,
		cfg.IncludeSpans,
	)
	if err != nil {
		return err
	}

	facts := ParseGLiNEROutput(raw)
	req := ApplyExtractionRequest{
		ContentHash:    job.ContentHash.String,
		ProfileName:    job.ProfileName,
		ProfileVersion: job.ProfileVersion,
		Facts:          facts,
	}
	if job.DocumentID.Valid {
		req.DocumentID = job.DocumentID.String
	}
	if job.RevisionID.Valid {
		req.RevisionID = job.RevisionID.Int64
	}

	res, err := w.svc.ApplyContentExtraction(ctx, req)
	if err != nil {
		return err
	}
	if res.Stale {
		return w.svc.queries.MarkExtractionJobStale(ctx, db.MarkExtractionJobStaleParams{
			ID:        job.ID,
			LastError: pgtype.Text{String: "content no longer in current revision", Valid: true},
		})
	}
	return w.svc.queries.CompleteExtractionJob(ctx, job.ID)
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
