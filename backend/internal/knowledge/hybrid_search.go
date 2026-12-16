package knowledge

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/jackc/pgx/v5"

	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

const (
	maxClientSpans    = 32
	maxClientVectors  = 24
	maxClientASTDepth = 12
	maxClientASTNodes = 24
)

// ValidateClientHints enforces strict structural, size, and numerical invariants on
// untrusted client-supplied query hints before they participate in search planning.
func ValidateClientHints(hints *ClientHints, query string, expectedDims int, expectedSpace string) error {
	if hints == nil {
		return nil
	}
	if expectedDims <= 0 {
		expectedDims = llmclient.DefaultEmbeddingDims
	}
	if expectedSpace != "" && strings.TrimSpace(hints.VectorSpace) != "" &&
		strings.TrimSpace(hints.VectorSpace) != expectedSpace {
		return fmt.Errorf("%w: incompatible client_hints.vector_space %q (expected %q)",
			ErrInvalidInput, hints.VectorSpace, expectedSpace)
	}
	if hints.Spans != nil {
		if len(hints.Spans.Items) > maxClientSpans {
			return fmt.Errorf("%w: too many client_hints.spans (%d > %d)",
				ErrInvalidInput, len(hints.Spans.Items), maxClientSpans)
		}
		queryRunes := utf8.RuneCountInString(strings.TrimSpace(query))
		for i, sp := range hints.Spans.Items {
			if strings.TrimSpace(sp.Text) == "" {
				return fmt.Errorf("%w: client_hints.spans[%d].text is required", ErrInvalidInput, i)
			}
			if normalizeClientSpanKind(sp.Kind) == "" {
				return fmt.Errorf("%w: invalid client_hints.spans[%d].kind %q", ErrInvalidInput, i, sp.Kind)
			}
			if queryRunes > 0 && (sp.Start < 0 || sp.End <= sp.Start || sp.End > queryRunes) {
				return fmt.Errorf("%w: client_hints.spans[%d] offsets [%d,%d) out of range [0,%d]",
					ErrInvalidInput, i, sp.Start, sp.End, queryRunes)
			}
		}
	}
	if hints.AST != nil {
		budget := maxClientASTNodes
		if err := validateClientAST(hints.AST, 0, &budget); err != nil {
			return err
		}
	}
	if len(hints.Vectors) > maxClientVectors {
		return fmt.Errorf("%w: too many client_hints.vectors (%d > %d)",
			ErrInvalidInput, len(hints.Vectors), maxClientVectors)
	}
	for key, vec := range hints.Vectors {
		if strings.TrimSpace(key) == "" {
			return fmt.Errorf("%w: client_hints.vectors key must be non-empty", ErrInvalidInput)
		}
		if err := validateUnitVector(vec, expectedDims); err != nil {
			return fmt.Errorf("%w: invalid client_hints.vectors[%q]: %v", ErrInvalidInput, key, err)
		}
	}
	return nil
}

func normalizeClientSpanKind(kind string) string {
	k := strings.ToLower(strings.TrimSpace(kind))
	switch k {
	case SpanKindWanted, SpanKindWantedCondition:
		return SpanKindWanted
	case SpanKindExcluded, SpanKindExcludedCondition:
		return SpanKindExcluded
	case SpanKindAlternative, SpanKindAlternativeCondition:
		return SpanKindAlternative
	case SpanKindFact, SpanKindAndGroup, SpanKindOrGroup, SpanKindNotGroup:
		return k
	default:
		return ""
	}
}

func validateClientAST(node *QueryAST, depth int, budget *int) error {
	if node == nil {
		return fmt.Errorf("%w: nil node in client_hints.ast", ErrInvalidInput)
	}
	if depth > maxClientASTDepth {
		return fmt.Errorf("%w: client_hints.ast exceeds max depth %d", ErrInvalidInput, maxClientASTDepth)
	}
	if *budget < 1 {
		return fmt.Errorf("%w: client_hints.ast exceeds max nodes %d", ErrInvalidInput, maxClientASTNodes)
	}
	*budget--

	switch node.Op {
	case QueryOpFact:
		if strings.TrimSpace(node.Text) == "" {
			return fmt.Errorf("%w: fact leaf in client_hints.ast requires non-empty text", ErrInvalidInput)
		}
		if len(node.Children) > 0 {
			return fmt.Errorf("%w: fact leaf in client_hints.ast must not have children", ErrInvalidInput)
		}
		return nil
	case QueryOpNot:
		if len(node.Children) != 1 {
			return fmt.Errorf("%w: not node in client_hints.ast must have exactly 1 child", ErrInvalidInput)
		}
		return validateClientAST(node.Children[0], depth+1, budget)
	case QueryOpAnd, QueryOpOr:
		if len(node.Children) < 2 {
			return fmt.Errorf("%w: %s node in client_hints.ast must have at least 2 children", ErrInvalidInput, node.Op)
		}
		for _, ch := range node.Children {
			if err := validateClientAST(ch, depth+1, budget); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("%w: invalid op %q in client_hints.ast", ErrInvalidInput, node.Op)
	}
}

func validateUnitVector(vec []float32, expectedDims int) error {
	if len(vec) != expectedDims {
		return fmt.Errorf("expected %d dims, got %d", expectedDims, len(vec))
	}
	var sumSq float64
	for _, x := range vec {
		f := float64(x)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("non-finite component")
		}
		sumSq += f * f
	}
	if math.Abs(sumSq-1.0) > 0.02 {
		return fmt.Errorf("expected unit L2 norm (got norm^2=%.4f)", sumSq)
	}
	return nil
}

func normalizeClientVectorMap(in map[string][]float32) map[string][]float32 {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string][]float32, len(in))
	for k, v := range in {
		trimmed := strings.TrimSpace(k)
		if trimmed == "" || len(v) == 0 {
			continue
		}
		cp := make([]float32, len(v))
		copy(cp, v)
		out[trimmed] = cp
	}
	return out
}

func normalizeClientSpans(in []QuerySpan) []QuerySpan {
	out := make([]QuerySpan, 0, len(in))
	for _, sp := range in {
		sp.Kind = normalizeClientSpanKind(sp.Kind)
		sp.Text = strings.TrimSpace(sp.Text)
		if sp.Kind != "" && sp.Text != "" {
			out = append(out, sp)
		}
	}
	return out
}

// resolveHybridNLQuery progressively resolves natural-language queries using any
// validated client_hints (AST, GLiNER spans, and/or RETRIEVAL_QUERY vectors),
// completing only missing stages on the server while keeping untrusted client data
// strictly out of shared PostgreSQL caches.
func (s *Service) resolveHybridNLQuery(
	ctx context.Context,
	rawQuery string,
	hints *ClientHints,
) (*QueryAST, map[string][]float32, *PlanTrace, error) {
	dims := int(s.embeddingDims)
	if dims <= 0 {
		dims = llmclient.DefaultEmbeddingDims
	}
	if err := ValidateClientHints(hints, rawQuery, dims, s.vectorSpace); err != nil {
		return nil, nil, nil, err
	}

	clientVecs := normalizeClientVectorMap(nil)
	if hints != nil {
		clientVecs = normalizeClientVectorMap(hints.Vectors)
	}

	trace := &PlanTrace{
		GLiNER:     "skipped",
		Embeddings: "skipped",
	}

	// Level 1b: Client supplied a complete QueryAST (skip GLiNER & operator classifier).
	if hints != nil && hints.AST != nil {
		ast := hints.AST.Clone()
		trace.GLiNER = "client"
		vecs, embSource, err := s.embedQueryLeavesHybrid(ctx, ast.Leaves(), nil, clientVecs)
		if err != nil {
			return nil, nil, nil, err
		}
		trace.Embeddings = embSource
		return ast, vecs, trace, nil
	}

	// Level 1: Client supplied GLiNER polarity spans (skip server GLiNER).
	if hints != nil && hints.Spans != nil {
		if rawQuery == "" {
			return nil, nil, nil, fmt.Errorf("%w: query is required when client_hints.spans is provided", ErrInvalidInput)
		}
		spans := normalizeClientSpans(hints.Spans.Items)
		ast, err := BuildQueryAST(rawQuery, spans)
		if err != nil {
			return nil, nil, nil, err
		}
		trace.GLiNER = "client"

		var serverPrecomputed map[string][]float32
		if clf := s.effectiveOperatorClassifier(); clf != nil {
			refined, leafVecs := refineASTWithEmbeddings(ctx, rawQuery, spans, ast, clf, true, clientVecs, s.vectorCacheOrNil())
			ast = refined
			// Only vectors NOT supplied by the client are server-computed.
			if len(leafVecs) > 0 {
				serverPrecomputed = make(map[string][]float32, len(leafVecs))
				for k, v := range leafVecs {
					if _, fromClient := clientVecs[k]; !fromClient {
						serverPrecomputed[k] = v
					}
				}
			}
		}

		vecs, embSource, err := s.embedQueryLeavesHybrid(ctx, ast.Leaves(), serverPrecomputed, clientVecs)
		if err != nil {
			return nil, nil, nil, err
		}
		trace.Embeddings = embSource
		return ast, vecs, trace, nil
	}

	// Level 0 / Level 2 without client spans or AST: check whether server GLiNER is configured.
	if s.queryParser == nil {
		// Graceful degradation on low-RAM search hosts with GLiNER disabled:
		// treat the entire query as a single semantic fact leaf (0 server ML if client sent vectors[rawQuery]).
		ast := &QueryAST{Op: QueryOpFact, Text: rawQuery}
		trace.GLiNER = "disabled"
		vecs, embSource, err := s.embedQueryLeavesHybrid(ctx, []string{rawQuery}, nil, clientVecs)
		if err != nil {
			return nil, nil, nil, err
		}
		trace.Embeddings = embSource
		return ast, vecs, trace, nil
	}

	// Server GLiNER is configured.
	// If no client vectors were provided, use the existing singleflight + parser cache path.
	if len(clientVecs) == 0 {
		ast, vecs, glinerSrc, embSrc, err := s.resolveServerNLQueryTraced(ctx, rawQuery)
		if err != nil {
			return nil, nil, nil, err
		}
		trace.GLiNER = glinerSrc
		trace.Embeddings = embSrc
		return ast, vecs, trace, nil
	}

	// Level 2 with server GLiNER enabled: reuse client-supplied vectors for matching leaves
	// while keeping client vectors strictly out of shared PostgreSQL caches.
	ast, serverPrecomputed, glinerSrc, err := s.parseWithServerGLiNER(ctx, rawQuery, clientVecs)
	if err != nil {
		return nil, nil, nil, err
	}
	trace.GLiNER = glinerSrc
	vecs, embSource, err := s.embedQueryLeavesHybrid(ctx, ast.Leaves(), serverPrecomputed, clientVecs)
	if err != nil {
		return nil, nil, nil, err
	}
	trace.Embeddings = embSource
	return ast, vecs, trace, nil
}

func (s *Service) effectiveOperatorClassifier() *SemanticOperatorClassifier {
	if s.opClassifier != nil {
		return s.opClassifier
	}
	if gp, ok := s.queryParser.(*GLiNERQueryParser); ok && gp != nil && gp.opClassifier != nil {
		return gp.opClassifier
	}
	return nil
}

func (s *Service) vectorCacheOrNil() QueryVectorCache {
	if s.pool == nil || s.queries == nil {
		return nil
	}
	return s
}

func (s *Service) parseWithServerGLiNER(
	ctx context.Context,
	query string,
	clientVecs map[string][]float32,
) (*QueryAST, map[string][]float32, string, error) {
	var cacheKey string
	if gp, ok := s.queryParser.(*GLiNERQueryParser); ok {
		cacheKey = gp.CacheKey(query)
	} else {
		sum := sha256.Sum256([]byte("custom|" + query))
		cacheKey = hex.EncodeToString(sum[:])
	}

	if s.queries != nil {
		rawAST, err := s.queries.GetQueryParserCache(ctx, cacheKey)
		if err == nil && len(rawAST) > 0 {
			var cached QueryAST
			if unmarshalErr := json.Unmarshal(rawAST, &cached); unmarshalErr == nil && cached.Op != "" {
				return &cached, nil, "cache", nil
			}
		} else if err != nil && !errors.Is(err, pgx.ErrNoRows) && ctx.Err() != nil {
			return nil, nil, "", ctx.Err()
		}
	}

	var (
		ast               *QueryAST
		serverPrecomputed map[string][]float32
		err               error
	)
	if gp, ok := s.queryParser.(*GLiNERQueryParser); ok {
		var leafVecs map[string][]float32
		ast, leafVecs, err = gp.ParseQueryWithVectors(ctx, query, clientVecs, s.vectorCacheOrNil())
		if err == nil && len(leafVecs) > 0 {
			serverPrecomputed = make(map[string][]float32, len(leafVecs))
			for k, v := range leafVecs {
				if _, fromClient := clientVecs[k]; !fromClient {
					serverPrecomputed[k] = v
				}
			}
		}
	} else {
		ast, err = s.queryParser.ParseQuery(ctx, query)
	}
	if err != nil {
		return nil, nil, "", err
	}

	if s.queries != nil && ast != nil {
		if rawAST, marshalErr := json.Marshal(ast); marshalErr == nil {
			_ = s.queries.UpsertQueryParserCache(ctx, db.UpsertQueryParserCacheParams{
				CacheKey:  cacheKey,
				QueryText: query,
				AstJson:   rawAST,
			})
		}
	}
	return ast, serverPrecomputed, "server", nil
}

func (s *Service) resolveServerNLQueryTraced(ctx context.Context, rawQuery string) (*QueryAST, map[string][]float32, string, string, error) {
	if s.queryEmbedder == nil && s.queries == nil {
		return nil, nil, "", "", fmt.Errorf("query embedding pipeline is not configured")
	}
	var cacheKey string
	if gp, ok := s.queryParser.(*GLiNERQueryParser); ok {
		cacheKey = gp.CacheKey(rawQuery)
	} else {
		sum := sha256.Sum256([]byte("custom|" + rawQuery))
		cacheKey = hex.EncodeToString(sum[:])
	}
	wasCached := false
	if s.queries != nil {
		if rawAST, err := s.queries.GetQueryParserCache(ctx, cacheKey); err == nil && len(rawAST) > 0 {
			wasCached = true
		}
	}
	ast, vecs, err := s.resolveNLQuery(ctx, rawQuery, true)
	if err != nil {
		return nil, nil, "", "", err
	}
	glinerSrc := "server"
	if wasCached {
		glinerSrc = "cache"
	}
	return ast, vecs, glinerSrc, "server", nil
}

// embedQueryLeavesHybrid resolves embeddings for all unique AST leaves while
// strictly isolating untrusted clientVectors from shared PostgreSQL caches.
func (s *Service) embedQueryLeavesHybrid(
	ctx context.Context,
	leaves []string,
	serverPrecomputed map[string][]float32,
	clientVectors map[string][]float32,
) (map[string][]float32, string, error) {
	vectors := make(map[string][]float32, len(leaves))
	if len(leaves) == 0 {
		return vectors, "skipped", nil
	}

	dims := s.embeddingDims
	if dims <= 0 {
		dims = llmclient.DefaultEmbeddingDims
	}
	taskType := llmclient.TaskTypeRetrievalQuery

	var (
		usedClient bool
		usedCache  bool
		usedServer bool
	)

	missing := make([]string, 0, len(leaves))
	seen := make(map[string]struct{}, len(leaves))
	for _, rawLeaf := range leaves {
		leaf := strings.TrimSpace(rawLeaf)
		if leaf == "" {
			continue
		}
		if _, dup := seen[leaf]; dup {
			continue
		}
		seen[leaf] = struct{}{}

		// 1. Client-supplied vector (request-scoped ONLY; never written to shared cache).
		if vec, ok := clientVectors[leaf]; ok && len(vec) == int(dims) {
			vectors[leaf] = vec
			usedClient = true
			continue
		}

		// 2. Server-precomputed vector from unified batch (safe to persist).
		if vec, ok := serverPrecomputed[leaf]; ok && len(vec) == int(dims) {
			vectors[leaf] = vec
			usedServer = true
			if s.queries != nil && s.embeddingModel != "" {
				_ = s.queries.UpsertQueryEmbeddingCache(ctx, db.UpsertQueryEmbeddingCacheParams{
					Model:     s.embeddingModel,
					Dims:      int32(len(vec)),
					TaskType:  taskType,
					QueryText: leaf,
					Column5:   FormatVector(vec),
				})
			}
			continue
		}

		// 3. Shared PostgreSQL query_embedding_cache.
		if s.queries != nil && s.embeddingModel != "" {
			cachedStr, err := s.queries.GetQueryEmbeddingCache(ctx, db.GetQueryEmbeddingCacheParams{
				Model:     s.embeddingModel,
				Dims:      dims,
				TaskType:  taskType,
				QueryText: leaf,
			})
			if err == nil {
				if vec, parseErr := ParseVector(cachedStr); parseErr == nil && len(vec) == int(dims) {
					vectors[leaf] = vec
					usedCache = true
					continue
				}
			} else if !errors.Is(err, pgx.ErrNoRows) {
				return nil, "", fmt.Errorf("read query embedding cache: %w", err)
			}
		}

		missing = append(missing, leaf)
	}

	if len(missing) > 0 {
		if s.queryEmbedder == nil || s.embeddingModel == "" {
			return nil, "", fmt.Errorf("query embedding pipeline is not configured")
		}
		usedServer = true
		for start := 0; start < len(missing); start += llmclient.MaxEmbeddingBatchSize {
			end := min(start+llmclient.MaxEmbeddingBatchSize, len(missing))
			chunk := missing[start:end]

			embedded, err := s.queryEmbedder.CreateEmbeddings(ctx, llmclient.EmbeddingsRequest{
				Model:      s.embeddingModel,
				Input:      chunk,
				Dimensions: int(dims),
				TaskType:   taskType,
			})
			if err != nil {
				return nil, "", fmt.Errorf("embed query leaves: %w", err)
			}
			if len(embedded) != len(chunk) {
				return nil, "", fmt.Errorf("embed query leaves: got %d vectors for %d leaves", len(embedded), len(chunk))
			}

			for i, leaf := range chunk {
				vec := embedded[i]
				vectors[leaf] = vec
				if s.queries != nil {
					_ = s.queries.UpsertQueryEmbeddingCache(ctx, db.UpsertQueryEmbeddingCacheParams{
						Model:     s.embeddingModel,
						Dims:      int32(len(vec)),
						TaskType:  taskType,
						QueryText: leaf,
						Column5:   FormatVector(vec),
					})
				}
			}
		}
	}

	return vectors, summarizeEmbeddingSource(usedClient, usedCache, usedServer), nil
}

func summarizeEmbeddingSource(usedClient, usedCache, usedServer bool) string {
	sources := 0
	if usedClient {
		sources++
	}
	if usedCache {
		sources++
	}
	if usedServer {
		sources++
	}
	if sources == 0 {
		return "skipped"
	}
	if sources > 1 {
		return "mixed"
	}
	if usedClient {
		return "client"
	}
	if usedCache {
		return "cache"
	}
	return "server"
}

// ErrCacheMiss is returned by CompileQuery when CacheOnly is true and either
// the query parser cache or query embedding cache does not contain the entry.
var ErrCacheMiss = errors.New("query cache miss")

// CompileQueryOptions configures natural-language compilation into a vector Condition
// suitable for persistent Percolator subscriptions.
type CompileQueryOptions struct {
	Query              string
	MinSimilarity      float64
	NegativeSimilarity float64
	TopK               int
	FactKeys           []string
	FactKeyPrefix      string
	CacheOnly          bool
}

// CompiledQuery holds the compiled vector Condition tree and parsed AST for a natural-language query.
type CompiledQuery struct {
	Condition   *Condition
	ParsedQuery *QueryAST
	PlanTrace   *PlanTrace
	VectorSpace string
}

// VectorSpace returns the configured embedding vector space identifier.
func (s *Service) VectorSpace() string {
	return strings.TrimSpace(s.vectorSpace)
}

// CompileQuery compiles a natural-language query into a vector Condition tree using the
// exact same GLiNER + SemanticOperatorClassifier + EmbeddingGemma pipeline as Search.
// When opts.CacheOnly is true, it only consults PostgreSQL query caches and returns
// ErrCacheMiss without invoking external ML services.
func (s *Service) CompileQuery(ctx context.Context, opts CompileQueryOptions) (*CompiledQuery, error) {
	rawQuery := strings.TrimSpace(opts.Query)
	if rawQuery == "" {
		return nil, fmt.Errorf("%w: query is required", ErrInvalidInput)
	}

	minSim := opts.MinSimilarity
	if minSim <= 0 {
		minSim = defaultNLMinSimilarity
	}
	negSim := opts.NegativeSimilarity
	if negSim <= 0 {
		negSim = minSim
	}
	topK := opts.TopK
	if topK <= 0 {
		topK = defaultNLTopK
	}
	embModel := strings.TrimSpace(s.embeddingModel)
	if embModel == "" {
		embModel = "embedding"
	}
	dims := s.embeddingDims
	if dims <= 0 {
		dims = llmclient.DefaultEmbeddingDims
	}

	var (
		ast   *QueryAST
		vecs  map[string][]float32
		trace *PlanTrace
		err   error
	)

	if opts.CacheOnly {
		trace = &PlanTrace{GLiNER: "cache", Embeddings: "cache"}
		if s.queryParser == nil {
			ast = &QueryAST{Op: QueryOpFact, Text: rawQuery}
			trace.GLiNER = "disabled"
		} else {
			if s.queries == nil {
				return nil, ErrCacheMiss
			}
			var cacheKey string
			if gp, ok := s.queryParser.(*GLiNERQueryParser); ok {
				cacheKey = gp.CacheKey(rawQuery)
			} else {
				sum := sha256.Sum256([]byte("custom|" + rawQuery))
				cacheKey = hex.EncodeToString(sum[:])
			}
			rawAST, cacheErr := s.queries.GetQueryParserCache(ctx, cacheKey)
			if cacheErr != nil || len(rawAST) == 0 {
				return nil, ErrCacheMiss
			}
			var cached QueryAST
			if unmarshalErr := json.Unmarshal(rawAST, &cached); unmarshalErr != nil || cached.Op == "" {
				return nil, ErrCacheMiss
			}
			ast = &cached
		}

		leaves := ast.Leaves()
		vecs = make(map[string][]float32, len(leaves))
		if len(leaves) > 0 {
			if s.pool == nil {
				return nil, ErrCacheMiss
			}
			unique := make([]string, 0, len(leaves))
			seen := make(map[string]struct{}, len(leaves))
			for _, rawLeaf := range leaves {
				leaf := strings.TrimSpace(rawLeaf)
				if leaf == "" {
					continue
				}
				if _, dup := seen[leaf]; dup {
					continue
				}
				seen[leaf] = struct{}{}
				unique = append(unique, leaf)
			}
			cachedVecs, vecErr := s.GetQueryVectors(ctx, embModel, dims, llmclient.TaskTypeRetrievalQuery, unique)
			if vecErr != nil {
				return nil, vecErr
			}
			for _, leaf := range unique {
				v, ok := cachedVecs[leaf]
				if !ok || len(v) != int(dims) {
					return nil, ErrCacheMiss
				}
				vecs[leaf] = v
			}
		}
	} else {
		ast, vecs, trace, err = s.resolveHybridNLQuery(ctx, rawQuery, nil)
		if err != nil {
			return nil, err
		}
	}

	cond, err := ast.ToConditionWithOptions(vecs, ConditionBuildOptions{
		Model:              embModel,
		MinSimilarity:      minSim,
		NegativeSimilarity: negSim,
		TopK:               topK,
		FactKeys:           normalizeSelectorList(opts.FactKeys),
		FactKeyPrefix:      strings.TrimSpace(opts.FactKeyPrefix),
	})
	if err != nil {
		return nil, err
	}

	return &CompiledQuery{
		Condition:   cond,
		ParsedQuery: ast,
		PlanTrace:   trace,
		VectorSpace: s.VectorSpace(),
	}, nil
}
