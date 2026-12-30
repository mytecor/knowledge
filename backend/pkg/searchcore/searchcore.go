// Package searchcore exposes the embeddable and remote-capable search engine
// of knowledge with zero domain coupling. Downstream Go services can either
// embed Engine in-process against a PostgreSQL/pgvector pool or point
// HTTPClient at a standalone `knowledge -role=search` process via the same
// Backend interface.
package searchcore

import (
	"context"
	"net/http"
	"strings"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/mytecor/knowledge/backend/internal/httpapi"
	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
	"github.com/mytecor/knowledge/backend/internal/migrate"
)

// Public type aliases re-exported from internal/knowledge so downstream modules
// depend only on pkg/searchcore without importing internal packages.
type (
	SearchQuery              = knowledge.SearchQuery
	SearchResult             = knowledge.SearchResult
	SearchHit                = knowledge.SearchHit
	MatchedEvidence          = knowledge.MatchedEvidence
	Condition                = knowledge.Condition
	VectorPredicate          = knowledge.VectorPredicate
	QueryAST                 = knowledge.QueryAST
	QueryComparison          = knowledge.QueryComparison
	ClientHints              = knowledge.ClientHints
	PlanTrace                = knowledge.PlanTrace
	MatchState               = knowledge.MatchState
	Polarity                 = knowledge.Polarity
	QueryChatCompleter       = knowledge.QueryChatCompleter
	QueryParser              = knowledge.QueryParser
	FactEmbedder             = knowledge.FactEmbedder
	DocumentSnapshot         = knowledge.DocumentSnapshot
	DocumentSummary          = knowledge.DocumentSummary
	DocumentListResult       = knowledge.DocumentListResult
	BatchGetDocumentsRequest = knowledge.BatchGetDocumentsRequest
	BatchGetDocumentsResult  = knowledge.BatchGetDocumentsResult
	FactView                 = knowledge.FactView
	FactEvidenceView         = knowledge.FactEvidenceView
	FactEmbeddingRef         = knowledge.FactEmbeddingRef
	ContentView              = knowledge.ContentView
	ContentKind              = knowledge.ContentKind
	EventPage                = knowledge.EventPage
	EventView                = knowledge.EventView
	CompileQueryOptions      = knowledge.CompileQueryOptions
	CompiledQuery            = knowledge.CompiledQuery
	IndexedFactKey           = knowledge.IndexedFactKey
	OpenNumericQuery         = knowledge.OpenNumericQuery
	OpenKeyMatch             = knowledge.OpenKeyMatch
	OpenResolveDecision      = knowledge.OpenResolveDecision
	OpenResolverConfig       = knowledge.OpenResolverConfig
	NumericInterval          = knowledge.NumericInterval
)

// QueryToInterval converts a comparison operator and numeric bound(s) into a NumericInterval.
func QueryToInterval(op string, val float64, valMax *float64) NumericInterval {
	return knowledge.QueryToInterval(op, val, valMax)
}

// ErrCacheMiss is returned by CompileQuery when CacheOnly is true and the query is not cached.
var ErrCacheMiss = knowledge.ErrCacheMiss

// EmbeddingVectorKey builds the canonical key used in BatchGetDocumentsResult.EmbeddingVectors.
func EmbeddingVectorKey(model string, dims int32, textHash string) string {
	return knowledge.EmbeddingVectorKey(model, dims, textHash)
}

// MigrateUp applies embedded PostgreSQL/pgvector schema migrations for a replica database
// and returns the number of newly applied migrations.
func MigrateUp(ctx context.Context, dbURL string) (int, error) {
	results, err := migrate.Up(ctx, dbURL)
	return len(results), err
}

// EnsurePostingsSchema ensures the search_fact_postings projection schema, triggers,
// and one-time backfill are applied. Once recorded in search_schema_state, subsequent
// calls return immediately without taking DDL locks.
func EnsurePostingsSchema(ctx context.Context, pool *pgxpool.Pool) error {
	return knowledge.EnsurePostingsSchema(ctx, pool)
}

const (
	NotModeKleene  = knowledge.NotModeKleene
	NotModeExclude = knowledge.NotModeExclude

	QueryOpFact = knowledge.QueryOpFact
	QueryOpCmp  = knowledge.QueryOpCmp
	QueryOpAnd  = knowledge.QueryOpAnd
	QueryOpOr   = knowledge.QueryOpOr
	QueryOpNot  = knowledge.QueryOpNot

	MatchMatched    = knowledge.MatchMatched
	MatchNotMatched = knowledge.MatchNotMatched
	MatchUnknown    = knowledge.MatchUnknown
)

// Backend is the unified interface implemented by both Embedded (in-process)
// and HTTPClient (remote search node) backends.
type Backend interface {
	Search(ctx context.Context, q SearchQuery) (*SearchResult, error)
	Ping(ctx context.Context) error
}

// ValidateClientHints validates untrusted client-supplied spans, ASTs, and vectors.
func ValidateClientHints(hints *ClientHints, query string, expectedDims int, expectedSpace string) error {
	return knowledge.ValidateClientHints(hints, query, expectedDims, expectedSpace)
}

// Options configures an embedded searchcore Engine.
type Options struct {
	EmbeddingModel       string
	EmbeddingDims        int32
	VectorSpace          string
	ParserBaseURL        string
	ParserAPIKey         string
	ParserModel          string
	ParserResponseFormat string
	ParserMaxTokens      int
	EmbedderBaseURL      string
	EmbedderAPIKey       string
	InteractiveDelay     time.Duration
	// Optional read-path accelerators for search replicas:
	// EnableVecTextCache caches exact vector-to-fact text_hash lookups in an LRU.
	// EnablePostingsIndex enables the in-memory CSR postings index (call
	// Engine.EnablePostingsIndex(ctx) to initialize its schema and warm it).
	EnableVecTextCache  bool
	VecTextCacheTTL     time.Duration
	EnablePostingsIndex bool
	EnableVectorIndex   bool
	// Optional custom provider overrides (primarily for testing or custom transports).
	ParserLLM   QueryChatCompleter
	QueryParser QueryParser
	Embedder    FactEmbedder
}

// Engine is an in-process Backend backed by PostgreSQL/pgvector.
type Engine struct {
	svc *knowledge.Service
}

// NewEngine constructs an embedded search engine over an existing pgxpool.Pool.
// Both ParserLLM/QueryParser and Embedder are optional; when omitted, the engine still
// serves structured vector Conditions, cached queries, and client-supplied hints.
func NewEngine(pool *pgxpool.Pool, opts Options) *Engine {
	svc := knowledge.NewService(pool)

	model := strings.TrimSpace(opts.EmbeddingModel)
	dims := opts.EmbeddingDims
	if dims <= 0 {
		dims = llmclient.DefaultEmbeddingDims
	}
	if model != "" {
		svc.SetEmbeddingConfig(model, dims)
	}
	if space := strings.TrimSpace(opts.VectorSpace); space != "" {
		svc.SetVectorSpace(space)
	}

	timeout := opts.InteractiveDelay
	if timeout <= 0 {
		timeout = 30 * time.Second
	}

	parser := opts.QueryParser
	if parser == nil {
		parserLLM := opts.ParserLLM
		parserModel := strings.TrimSpace(opts.ParserModel)
		if parserLLM == nil && strings.TrimSpace(opts.ParserBaseURL) != "" && parserModel != "" {
			parserLLM = llmclient.NewClient(llmclient.Config{
				BaseURL:    strings.TrimSpace(opts.ParserBaseURL),
				APIKey:     opts.ParserAPIKey,
				Model:      parserModel,
				HTTPClient: &http.Client{Timeout: timeout},
			})
		}
		if parserLLM != nil {
			parser = knowledge.NewLLMQueryParser(parserLLM, knowledge.LLMQueryParserConfig{
				Model:          parserModel,
				ResponseFormat: opts.ParserResponseFormat,
				MaxTokens:      opts.ParserMaxTokens,
			})
		}
	}

	embedder := opts.Embedder
	if embedder == nil && strings.TrimSpace(opts.EmbedderBaseURL) != "" && model != "" {
		embedder = llmclient.NewClient(llmclient.Config{
			BaseURL:    strings.TrimSpace(opts.EmbedderBaseURL),
			APIKey:     opts.EmbedderAPIKey,
			Model:      model,
			HTTPClient: &http.Client{Timeout: timeout},
		})
	}

	if parser != nil || embedder != nil {
		svc.SetSearchPipeline(parser, embedder)
	}
	if opts.EnableVecTextCache {
		svc.EnableVecTextCache(opts.VecTextCacheTTL)
	}

	return &Engine{svc: svc}
}

// EnablePostingsIndex ensures the search_fact_postings projection schema and
// triggers exist, initializes the in-memory CSR postings index, and warms it
// asynchronously in the background.
func (e *Engine) EnablePostingsIndex(ctx context.Context) error {
	return e.svc.EnablePostingsIndex(ctx)
}

// EnableVectorIndex initializes the in-memory int8-quantized fact vector matrix
// (with exact halfvec boundary re-scoring) and warms it asynchronously.
func (e *Engine) EnableVectorIndex(ctx context.Context) {
	e.svc.EnableVectorIndex(ctx)
}

// GCOrphanedFactEmbeddings deletes up to limit unreferenced rows from
// fact_embedding_cache and invalidates in-memory vector caches if rows were removed.
func (e *Engine) GCOrphanedFactEmbeddings(ctx context.Context, limit int) (int64, error) {
	return e.svc.GCOrphanedFactEmbeddings(ctx, limit)
}

// Search executes a structured, natural-language, or hybrid client-assisted query.
func (e *Engine) Search(ctx context.Context, q SearchQuery) (*SearchResult, error) {
	return e.svc.Search(ctx, q)
}

// ResolveOpenConditions resolves any open-schema FactQuery numeric leaves in c
// against currently indexed (fact_key, unit) pairs.
func (e *Engine) ResolveOpenConditions(ctx context.Context, c *Condition, sources []string, unitConversions map[string]map[string]float64) (*Condition, error) {
	return e.svc.ResolveOpenConditions(ctx, c, sources, unitConversions)
}

// CompileQuery compiles a natural-language query into a Condition tree
// using the exact same LLM query parser + leaf embedding pipeline as Search.
func (e *Engine) CompileQuery(ctx context.Context, opts CompileQueryOptions) (*CompiledQuery, error) {
	return e.svc.CompileQuery(ctx, opts)
}

// VectorSpace returns the configured embedding vector space identifier.
func (e *Engine) VectorSpace() string {
	return e.svc.VectorSpace()
}

// Ping verifies database connectivity.
func (e *Engine) Ping(ctx context.Context) error {
	return e.svc.Ping(ctx)
}

// HTTPHandler returns a read-only HTTP handler exposing /v1/search, /v1/search/parse,
// and /healthz (optionally protected by Bearer APIKeys).
func (e *Engine) HTTPHandler(apiKeys ...string) http.Handler {
	return httpapi.NewServerWithOptions(e.svc, httpapi.ServerOptions{
		APIKeys:    apiKeys,
		SearchOnly: true,
	})
}
