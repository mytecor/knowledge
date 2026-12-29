package knowledge

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"

	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

const (
	defaultNLMinSimilarity = 0.65
	maxSearchLimit         = 50000
)

type evalOutcome struct {
	state           MatchState
	score           float64
	positiveMatches int
	matches         []MatchedEvidence
}

// evalSet represents the per-document evaluation of a condition plus the implicit
// state for all documents in scope not explicitly listed in docs.
type evalSet struct {
	docs         map[string]evalOutcome
	defaultState MatchState
}

type searchScope struct {
	asOf              *time.Time
	sources           []string
	notMode           string
	candidateDocIDs   []string
	unitConversions   map[string]map[string]float64
	exactFilterOnly   bool
	idsOnly           bool
	prefetchedVecs    map[string][]textHashSim
	prefetchedVecEval map[string]evalSet
}

// Search evaluates a natural-language query (parsed via GLiNER2.5 + batch leaf
// embeddings) and/or a nested 3-valued boolean condition combining exact typed
// filters, vector similarity (pgvector/HNSW),
// content hashes, document/source scoping, partial matching, and temporal as_of snapshots.
func (s *Service) Search(ctx context.Context, q SearchQuery) (*SearchResult, error) {
	if q.Limit <= 0 {
		q.Limit = 50
	} else if q.Limit > maxSearchLimit {
		q.Limit = maxSearchLimit
	}
	if q.Offset < 0 {
		q.Offset = 0
	}

	notMode := strings.ToLower(strings.TrimSpace(q.NotMode))
	if notMode == "" {
		if strings.TrimSpace(q.Query) != "" {
			notMode = NotModeExclude
		} else {
			notMode = NotModeKleene
		}
	}
	if notMode != NotModeKleene && notMode != NotModeExclude {
		return nil, fmt.Errorf("%w: invalid not_mode %q (expected kleene or exclude)", ErrInvalidInput, q.NotMode)
	}

	// Explicit empty document_ids list means caller pre-filtered to 0 candidates.
	if q.DocumentIDs != nil && len(q.DocumentIDs) == 0 {
		return &SearchResult{Total: 0, FullCount: 0, PartialCount: 0, Hits: []SearchHit{}}, nil
	}

	rawSources := make([]string, 0, len(q.Sources)+1)
	if strings.TrimSpace(q.Source) != "" {
		rawSources = append(rawSources, q.Source)
	}
	rawSources = append(rawSources, q.Sources...)

	candidateIDs := normalizeSelectorList(q.DocumentIDs)
	if q.DocumentIDs != nil && len(candidateIDs) == 0 {
		return &SearchResult{Total: 0, FullCount: 0, PartialCount: 0, Hits: []SearchHit{}}, nil
	}

	scope := searchScope{
		asOf:            q.AsOf,
		sources:         normalizeSelectorList(rawSources),
		notMode:         notMode,
		candidateDocIDs: candidateIDs,
		unitConversions: q.UnitConversions,
		exactFilterOnly: !q.IncludeUnknown && !q.IncludePartial,
		idsOnly:         q.IDsOnly,
	}

	var (
		parsedAST *QueryAST
		nlCond    *Condition
		planTrace *PlanTrace
	)

	planStarted := time.Now()
	rawQuery := strings.TrimSpace(q.Query)
	if rawQuery != "" || q.ClientHints != nil {
		if rawQuery == "" && (q.ClientHints == nil || q.ClientHints.AST == nil) {
			return nil, fmt.Errorf("%w: query or client_hints.ast is required when client_hints is set", ErrInvalidInput)
		}

		ast, vectors, trace, err := s.resolveHybridNLQuery(ctx, rawQuery, q.ClientHints)
		if err != nil {
			return nil, err
		}
		parsedAST = ast
		planTrace = trace

		minSim := q.MinSimilarity
		if minSim <= 0 {
			minSim = defaultNLMinSimilarity
		}
		negSim := q.NegativeSimilarity
		if negSim <= 0 {
			negSim = minSim
		}
		embModel := s.embeddingModel
		if embModel == "" {
			embModel = "embedding"
		}

		nlCond, err = ast.ToConditionWithOptions(vectors, ConditionBuildOptions{
			Model:              embModel,
			MinSimilarity:      minSim,
			NegativeSimilarity: negSim,
			TopK:               q.TopK,
			FactKeys:           normalizeSelectorList(q.FactKeys),
			FactKeyPrefix:      strings.TrimSpace(q.FactKeyPrefix),
		})
		if err != nil {
			return nil, err
		}
		planTrace.PlanMs = float64(time.Since(planStarted).Microseconds()) / 1000.0
	} else if q.Condition != nil {
		embSrc := "skipped"
		if containsVectorCondition(q.Condition) {
			embSrc = "client"
		}
		planTrace = &PlanTrace{
			GLiNER:     "skipped",
			Embeddings: embSrc,
			PlanMs:     float64(time.Since(planStarted).Microseconds()) / 1000.0,
		}
	}

	if nlCond == nil && q.Condition == nil {
		return s.listAllActiveDocuments(ctx, q, scope)
	}

	if q.Condition != nil && containsOpenFactQuery(q.Condition) {
		resolvedCond, err := s.resolveOpenFactQueries(ctx, q.Condition, scope)
		if err != nil {
			return nil, err
		}
		q.Condition = resolvedCond
	}

	indexStarted := time.Now()

	var (
		resultSet     evalSet
		hits          []SearchHit
		fullCount     int
		partialCount  int
		usedDensePath bool
	)
	if nlCond != nil && q.Condition != nil && !q.IncludeUnknown {
		// Evaluate structural condition strictly first (applies to both full and partial tiers),
		// then evaluate the natural-language semantic tree strictly over matched candidate IDs.
		filterScope := scope
		filterScope.exactFilterOnly = true
		filterSet, err := s.evalCondition(ctx, normalizeCondition(q.Condition, filterScope.notMode), filterScope)
		if err != nil {
			return nil, err
		}

		var filterMatches map[string]evalOutcome
		var filteredIDs []string
		if filterSet.defaultState == MatchMatched {
			allIDs, err := s.listScopeDocumentIDs(ctx, filterScope)
			if err != nil {
				return nil, err
			}
			filterMatches = make(map[string]evalOutcome, len(allIDs))
			filteredIDs = make([]string, 0, len(allIDs))
			for _, docID := range allIDs {
				out, exists := filterSet.docs[docID]
				if !exists {
					out = evalOutcome{state: MatchMatched, score: 1.0}
				}
				if out.state == MatchMatched {
					filterMatches[docID] = out
					filteredIDs = append(filteredIDs, docID)
				}
			}
		} else {
			filterMatches = make(map[string]evalOutcome, len(filterSet.docs))
			filteredIDs = make([]string, 0, len(filterSet.docs))
			for docID, out := range filterSet.docs {
				if out.state == MatchMatched {
					filterMatches[docID] = out
					filteredIDs = append(filteredIDs, docID)
				}
			}
		}

		if len(filteredIDs) == 0 {
			return &SearchResult{
				Total:       0,
				ParsedQuery: parsedAST,
				Hits:        []SearchHit{},
			}, nil
		}

		nlScope := scope
		nlScope.candidateDocIDs = filteredIDs
		nlSet, err := s.evalCondition(ctx, normalizeCondition(nlCond, nlScope.notMode), nlScope)
		if err != nil {
			return nil, err
		}

		merged := make(map[string]evalOutcome, len(filteredIDs))
		for _, docID := range filteredIDs {
			fOut := filterMatches[docID]
			nOut, ok := nlSet.docs[docID]
			if !ok {
				score := 0.0
				if nlSet.defaultState == MatchMatched {
					score = 1.0
				}
				nOut = evalOutcome{state: nlSet.defaultState, score: score}
			}
			if !scope.idsOnly {
				nOut.matches = append(append([]MatchedEvidence(nil), fOut.matches...), nOut.matches...)
			}
			merged[docID] = nOut
		}
		resultSet = evalSet{docs: merged, defaultState: MatchNotMatched}
	} else {
		effectiveCond := q.Condition
		if nlCond != nil {
			if effectiveCond != nil {
				effectiveCond = &Condition{And: []*Condition{nlCond, effectiveCond}}
			} else {
				effectiveCond = nlCond
			}
		}
		effectiveCond = normalizeCondition(effectiveCond, scope.notMode)

		// Direct dense CSR path for pure vector trees when ids_only is requested
		// and the in-memory postings index is enabled.
		if scope.idsOnly && scope.asOf == nil && s.postingsIdx != nil &&
			(len(scope.candidateDocIDs) == 0 || len(scope.candidateDocIDs) > smallCandidateCutoff) &&
			isPureVectorConditionTree(effectiveCond) {
			if snap, syncErr := s.postingsIdx.Sync(ctx); syncErr == nil && snap != nil {
				if err := s.prefetchMatchedFactTexts(ctx, []*Condition{effectiveCond}, &scope); err != nil {
					return nil, err
				}
				var (
					defaultState MatchState
					ovDocs       map[string]evalOutcome
				)
				hits, fullCount, partialCount, defaultState, ovDocs = snap.EvalTreeIDsOnly(
					effectiveCond,
					scope.prefetchedVecs,
					scope,
					q.IncludePartial,
					q.IncludeUnknown,
				)
				if defaultState == MatchMatched || (q.IncludeUnknown && defaultState == MatchUnknown) {
					allDocIDs, err := s.listScopeDocumentIDs(ctx, scope)
					if err != nil {
						return nil, err
					}
					defaultScore := 0.0
					if defaultState == MatchMatched {
						defaultScore = 1.0
					}
					for _, docID := range allDocIDs {
						if idx, inBase := snap.docIDToIdx[docID]; inBase {
							if len(snap.replacedMask) == 0 || (snap.replacedMask[idx>>6]&(1<<(idx&63))) == 0 {
								continue
							}
						}
						if _, inOv := ovDocs[docID]; inOv {
							continue
						}
						if defaultState == MatchMatched {
							fullCount++
						}
						hits = append(hits, SearchHit{
							DocumentID: docID,
							State:      defaultState,
							Score:      defaultScore,
						})
					}
				}
				usedDensePath = true
			}
		}

		if !usedDensePath {
			var err error
			resultSet, err = s.evalCondition(ctx, effectiveCond, scope)
			if err != nil {
				return nil, err
			}
		}
	}

	if !usedDensePath {
		hits = make([]SearchHit, 0, len(resultSet.docs))

		appendOutcome := func(docID string, out evalOutcome) {
			switch {
			case out.state == MatchMatched:
				fullCount++
				h := SearchHit{
					DocumentID:      docID,
					State:           MatchMatched,
					Score:           out.score,
					PositiveMatches: out.positiveMatches,
				}
				if !q.IDsOnly {
					h.Matches = out.matches
				}
				hits = append(hits, h)
			case q.IncludePartial && out.state == MatchUnknown && out.positiveMatches > 0:
				partialCount++
				h := SearchHit{
					DocumentID:      docID,
					State:           MatchUnknown,
					Score:           out.score,
					Partial:         true,
					PositiveMatches: out.positiveMatches,
				}
				if !q.IDsOnly {
					h.Matches = out.matches
				}
				hits = append(hits, h)
			case q.IncludeUnknown && out.state == MatchUnknown:
				h := SearchHit{
					DocumentID:      docID,
					State:           MatchUnknown,
					Score:           out.score,
					PositiveMatches: out.positiveMatches,
				}
				if !q.IDsOnly {
					h.Matches = out.matches
				}
				hits = append(hits, h)
			}
		}

		if resultSet.defaultState == MatchMatched || (q.IncludeUnknown && resultSet.defaultState == MatchUnknown) {
			allDocIDs, err := s.listScopeDocumentIDs(ctx, scope)
			if err != nil {
				return nil, err
			}
			for _, docID := range allDocIDs {
				out, exists := resultSet.docs[docID]
				if !exists {
					score := 0.0
					if resultSet.defaultState == MatchMatched {
						score = 1.0
					}
					out = evalOutcome{state: resultSet.defaultState, score: score}
				}
				appendOutcome(docID, out)
			}
		} else {
			for docID, out := range resultSet.docs {
				appendOutcome(docID, out)
			}
		}
	}

	sort.Slice(hits, func(i, j int) bool {
		ri := hitRankTier(hits[i])
		rj := hitRankTier(hits[j])
		if ri != rj {
			return ri < rj
		}
		if hits[i].Partial && hits[i].PositiveMatches != hits[j].PositiveMatches {
			return hits[i].PositiveMatches > hits[j].PositiveMatches
		}
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].DocumentID < hits[j].DocumentID
	})

	if planTrace != nil {
		planTrace.IndexMs = float64(time.Since(indexStarted).Microseconds()) / 1000.0
	}

	total := len(hits)
	if q.Offset >= total {
		return &SearchResult{
			Total:        total,
			FullCount:    fullCount,
			PartialCount: partialCount,
			ParsedQuery:  parsedAST,
			PlanTrace:    planTrace,
			Hits:         []SearchHit{},
		}, nil
	}
	end := min(q.Offset+q.Limit, total)
	pageHits := hits[q.Offset:end]

	if !q.IDsOnly && len(pageHits) > 0 {
		if err := s.enrichHitEvidences(ctx, pageHits, q.AsOf != nil); err != nil {
			return nil, err
		}
		if planTrace != nil {
			planTrace.IndexMs = float64(time.Since(indexStarted).Microseconds()) / 1000.0
		}
	}

	return &SearchResult{
		Total:        total,
		FullCount:    fullCount,
		PartialCount: partialCount,
		ParsedQuery:  parsedAST,
		PlanTrace:    planTrace,
		Hits:         pageHits,
	}, nil
}

func hitRankTier(h SearchHit) int {
	if h.State == MatchMatched {
		return 0
	}
	if h.Partial {
		return 1
	}
	return 2
}

// resolveNLQuery coalesces concurrent identical NL query parses via singleflight,
// reads/writes PostgreSQL query_parser_cache, and optionally resolves leaf embeddings.
func (s *Service) resolveNLQuery(ctx context.Context, rawQuery string, needVectors bool) (*QueryAST, map[string][]float32, error) {
	query := strings.TrimSpace(rawQuery)
	if query == "" {
		return nil, nil, fmt.Errorf("%w: query is required", ErrInvalidInput)
	}

	var cacheKey string
	if gp, ok := s.queryParser.(*GLiNERQueryParser); ok {
		cacheKey = gp.CacheKey(query)
	} else {
		sum := sha256.Sum256([]byte("custom|" + query))
		cacheKey = hex.EncodeToString(sum[:])
	}
	flightKey := fmt.Sprintf("%s|%v|%s|%d", cacheKey, needVectors, s.embeddingModel, s.embeddingDims)

	s.nlFlightMu.Lock()
	if s.nlFlights == nil {
		s.nlFlights = make(map[string]*nlQueryFlight)
	}
	if f, ok := s.nlFlights[flightKey]; ok {
		s.nlFlightMu.Unlock()
		select {
		case <-f.done:
			if f.err != nil {
				return nil, nil, f.err
			}
			return f.ast.Clone(), cloneVectorMap(f.vectors), nil
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		}
	}
	f := &nlQueryFlight{done: make(chan struct{})}
	s.nlFlights[flightKey] = f
	s.nlFlightMu.Unlock()

	ast, vectors, err := s.parseAndEmbedUncoalesced(ctx, cacheKey, query, needVectors)
	f.ast = ast
	f.vectors = vectors
	f.err = err
	close(f.done)

	s.nlFlightMu.Lock()
	delete(s.nlFlights, flightKey)
	s.nlFlightMu.Unlock()

	if err != nil {
		return nil, nil, err
	}
	return ast.Clone(), cloneVectorMap(vectors), nil
}

func (s *Service) parseAndEmbedUncoalesced(ctx context.Context, cacheKey, query string, needVectors bool) (*QueryAST, map[string][]float32, error) {
	// 1. Check persistent PostgreSQL query_parser_cache first.
	if s.queries != nil {
		rawAST, err := s.queries.GetQueryParserCache(ctx, cacheKey)
		if err == nil && len(rawAST) > 0 {
			var cached QueryAST
			if unmarshalErr := json.Unmarshal(rawAST, &cached); unmarshalErr == nil && cached.Op != "" {
				if !needVectors {
					return &cached, nil, nil
				}
				vecs, err := s.embedQueryLeaves(ctx, cached.Leaves(), nil)
				if err != nil {
					return nil, nil, err
				}
				return &cached, vecs, nil
			}
		} else if err != nil && !errors.Is(err, pgx.ErrNoRows) && ctx.Err() != nil {
			return nil, nil, ctx.Err()
		}
	}

	// 2. Cache miss: invoke query parser (with unified vector batching when supported).
	var (
		ast         *QueryAST
		precomputed map[string][]float32
		err         error
	)
	if gp, ok := s.queryParser.(*GLiNERQueryParser); ok && needVectors {
		ast, precomputed, err = gp.ParseQueryWithVectors(ctx, query, nil, s)
	} else {
		ast, err = s.queryParser.ParseQuery(ctx, query)
	}
	if err != nil {
		return nil, nil, err
	}

	// Persist parsed AST in PostgreSQL query_parser_cache (best-effort).
	if s.queries != nil && ast != nil {
		if rawAST, marshalErr := json.Marshal(ast); marshalErr == nil {
			_ = s.queries.UpsertQueryParserCache(ctx, db.UpsertQueryParserCacheParams{
				CacheKey:  cacheKey,
				QueryText: query,
				AstJson:   rawAST,
			})
		}
	}

	if !needVectors {
		return ast, nil, nil
	}
	vectors, err := s.embedQueryLeaves(ctx, ast.Leaves(), precomputed)
	if err != nil {
		return nil, nil, err
	}
	return ast, vectors, nil
}

func cloneVectorMap(in map[string][]float32) map[string][]float32 {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string][]float32, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func (s *Service) enrichHitEvidences(ctx context.Context, hits []SearchHit, includeRevoked bool) error {
	factIDSet := make(map[int64]struct{})
	for _, h := range hits {
		for _, m := range h.Matches {
			if m.FactID > 0 {
				factIDSet[m.FactID] = struct{}{}
			}
		}
	}
	if len(factIDSet) == 0 {
		return nil
	}
	factIDs := make([]int64, 0, len(factIDSet))
	for id := range factIDSet {
		factIDs = append(factIDs, id)
	}

	rows, err := s.queries.ListPrimaryEvidenceSourcesByFactIDs(ctx, db.ListPrimaryEvidenceSourcesByFactIDsParams{
		Column1:        factIDs,
		IncludeRevoked: includeRevoked,
	})
	if err != nil {
		return fmt.Errorf("enrich matched evidences: %w", err)
	}

	byFact := make(map[int64]db.ListPrimaryEvidenceSourcesByFactIDsRow, len(rows))
	for _, r := range rows {
		byFact[r.DocumentFactID] = r
	}

	for i := range hits {
		for j := range hits[i].Matches {
			fid := hits[i].Matches[j].FactID
			if fid == 0 {
				continue
			}
			src, ok := byFact[fid]
			if !ok {
				continue
			}
			if src.ContentHash.Valid {
				hits[i].Matches[j].ContentHash = src.ContentHash.String
			}
			if src.ContentKind.Valid {
				hits[i].Matches[j].ContentKind = src.ContentKind.String
			}
			if src.MediaRef.Valid {
				hits[i].Matches[j].MediaRef = src.MediaRef.String
			}
			if src.Excerpt.Valid {
				hits[i].Matches[j].Excerpt = src.Excerpt.String
			}
		}
	}
	return nil
}

// GetQueryVectors implements QueryVectorCache against PostgreSQL query_embedding_cache.
func (s *Service) GetQueryVectors(ctx context.Context, model string, dims int32, taskType string, texts []string) (map[string][]float32, error) {
	out := make(map[string][]float32, len(texts))
	if len(texts) == 0 {
		return out, nil
	}
	rows, err := s.pool.Query(ctx, `
		SELECT query_text, embedding::text
		FROM query_embedding_cache
		WHERE model = $1
		  AND dims = $2
		  AND task_type = $3
		  AND query_text = ANY($4::text[])
	`, model, dims, taskType, texts)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	for rows.Next() {
		var txt, vecStr string
		if err := rows.Scan(&txt, &vecStr); err != nil {
			return nil, err
		}
		if vec, parseErr := ParseVector(vecStr); parseErr == nil && len(vec) == int(dims) {
			out[txt] = vec
		}
	}
	return out, rows.Err()
}

// PutQueryVectors implements QueryVectorCache against PostgreSQL query_embedding_cache.
func (s *Service) PutQueryVectors(ctx context.Context, model string, dims int32, taskType string, vectors map[string][]float32) {
	for txt, vec := range vectors {
		if len(vec) == 0 {
			continue
		}
		_ = s.queries.UpsertQueryEmbeddingCache(ctx, db.UpsertQueryEmbeddingCacheParams{
			Model:     model,
			Dims:      int32(len(vec)),
			TaskType:  taskType,
			QueryText: txt,
			Column5:   FormatVector(vec),
		})
	}
}

// embedQueryLeaves resolves embeddings for all unique AST leaves in one batch call,
// reusing precomputed vectors (from unified ParseQueryWithVectors) and cached query
// vectors from query_embedding_cache when available.
func (s *Service) embedQueryLeaves(ctx context.Context, leaves []string, precomputed map[string][]float32) (map[string][]float32, error) {
	vectors := make(map[string][]float32, len(leaves))
	if len(leaves) == 0 {
		return vectors, nil
	}

	dims := s.embeddingDims
	if dims <= 0 {
		dims = llmclient.DefaultEmbeddingDims
	}
	taskType := llmclient.TaskTypeRetrievalQuery

	missing := make([]string, 0, len(leaves))
	for _, leaf := range leaves {
		if vec, ok := precomputed[leaf]; ok && len(vec) == int(dims) {
			vectors[leaf] = vec
			_ = s.queries.UpsertQueryEmbeddingCache(ctx, db.UpsertQueryEmbeddingCacheParams{
				Model:     s.embeddingModel,
				Dims:      int32(len(vec)),
				TaskType:  taskType,
				QueryText: leaf,
				Column5:   FormatVector(vec),
			})
			continue
		}
		cachedStr, err := s.queries.GetQueryEmbeddingCache(ctx, db.GetQueryEmbeddingCacheParams{
			Model:     s.embeddingModel,
			Dims:      dims,
			TaskType:  taskType,
			QueryText: leaf,
		})
		if err == nil {
			if vec, parseErr := ParseVector(cachedStr); parseErr == nil && len(vec) == int(dims) {
				vectors[leaf] = vec
				continue
			}
		} else if !errors.Is(err, pgx.ErrNoRows) {
			return nil, fmt.Errorf("read query embedding cache: %w", err)
		}
		missing = append(missing, leaf)
	}

	if len(missing) == 0 {
		return vectors, nil
	}

	// Batch embed all cache misses in chunks up to MaxEmbeddingBatchSize.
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
			return nil, fmt.Errorf("embed query leaves: %w", err)
		}
		if len(embedded) != len(chunk) {
			return nil, fmt.Errorf("embed query leaves: got %d vectors for %d leaves", len(embedded), len(chunk))
		}

		for i, leaf := range chunk {
			vec := embedded[i]
			vectors[leaf] = vec
			_ = s.queries.UpsertQueryEmbeddingCache(ctx, db.UpsertQueryEmbeddingCacheParams{
				Model:     s.embeddingModel,
				Dims:      int32(len(vec)),
				TaskType:  taskType,
				QueryText: leaf,
				Column5:   FormatVector(vec),
			})
		}
	}

	return vectors, nil
}

// ParseVector parses a pgvector text representation ("[0.1,0.2,...]") into []float32.
func ParseVector(raw string) ([]float32, error) {
	s := strings.TrimSpace(raw)
	s = strings.TrimPrefix(s, "[")
	s = strings.TrimSuffix(s, "]")
	if s == "" {
		return nil, fmt.Errorf("empty vector")
	}
	parts := strings.Split(s, ",")
	out := make([]float32, len(parts))
	for i, p := range parts {
		v, err := strconv.ParseFloat(strings.TrimSpace(p), 32)
		if err != nil {
			return nil, err
		}
		out[i] = float32(v)
	}
	return out, nil
}

func (s *Service) listScopeDocumentIDs(ctx context.Context, scope searchScope) ([]string, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT id
		FROM documents
		WHERE deleted_at IS NULL
		  AND ($1::text[] IS NULL OR source = ANY($1::text[]))
		  AND ($2::text[] IS NULL OR id = ANY($2::text[]))
		ORDER BY id
	`, scope.sources, scope.candidateDocIDs)
	if err != nil {
		return nil, fmt.Errorf("list scope documents: %w", err)
	}
	defer rows.Close()

	var ids []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		ids = append(ids, id)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return ids, nil
}

func (s *Service) listAllActiveDocuments(ctx context.Context, q SearchQuery, scope searchScope) (*SearchResult, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT id
		FROM documents
		WHERE deleted_at IS NULL
		  AND ($1::text[] IS NULL OR source = ANY($1::text[]))
		  AND ($2::text[] IS NULL OR id = ANY($2::text[]))
		ORDER BY id
		LIMIT $3 OFFSET $4
	`, scope.sources, scope.candidateDocIDs, q.Limit, q.Offset)
	if err != nil {
		return nil, fmt.Errorf("list documents: %w", err)
	}
	defer rows.Close()

	hits := make([]SearchHit, 0)
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		hits = append(hits, SearchHit{
			DocumentID: id,
			State:      MatchMatched,
			Score:      1.0,
		})
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	var total int
	if err := s.pool.QueryRow(ctx, `
		SELECT COUNT(*)
		FROM documents
		WHERE deleted_at IS NULL
		  AND ($1::text[] IS NULL OR source = ANY($1::text[]))
		  AND ($2::text[] IS NULL OR id = ANY($2::text[]))
	`, scope.sources, scope.candidateDocIDs).Scan(&total); err != nil {
		return nil, err
	}
	return &SearchResult{Total: total, FullCount: total, Hits: hits}, nil
}

func (s *Service) evalCondition(ctx context.Context, c *Condition, scope searchScope) (evalSet, error) {
	switch {
	case len(c.And) > 0:
		return s.evalAnd(ctx, c.And, scope)
	case len(c.Or) > 0:
		return s.evalOr(ctx, c.Or, scope)
	case c.Not != nil:
		return s.evalNot(ctx, c.Not, scope)
	case c.Vector != nil:
		return s.evalVector(ctx, c.Vector, scope)
	case c.ContentHash != "":
		return s.evalContentHash(ctx, c.ContentHash, scope)
	case c.FactKey != "":
		return s.evalFactPredicate(ctx, c, scope)
	default:
		return evalSet{}, fmt.Errorf("%w: empty search condition", ErrInvalidInput)
	}
}

func containsVectorCondition(c *Condition) bool {
	if c == nil {
		return false
	}
	if c.Vector != nil {
		return true
	}
	if c.Not != nil {
		return containsVectorCondition(c.Not)
	}
	for _, ch := range c.And {
		if containsVectorCondition(ch) {
			return true
		}
	}
	for _, ch := range c.Or {
		if containsVectorCondition(ch) {
			return true
		}
	}
	return false
}

func (s *Service) evalChildrenParallel(ctx context.Context, children []*Condition, scope searchScope) ([]evalSet, error) {
	if len(children) == 1 {
		set, err := s.evalCondition(ctx, children[0], scope)
		if err != nil {
			return nil, err
		}
		return []evalSet{set}, nil
	}

	childCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	sets := make([]evalSet, len(children))
	var (
		wg       sync.WaitGroup
		errMu    sync.Mutex
		firstErr error
	)

	for i, ch := range children {
		wg.Add(1)
		go func(idx int, cond *Condition) {
			defer wg.Done()
			set, err := s.evalCondition(childCtx, cond, scope)
			if err != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = err
					cancel()
				}
				errMu.Unlock()
				return
			}
			sets[idx] = set
		}(i, ch)
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return sets, nil
}

func narrowCandidateDocIDs(set evalSet, existing []string) ([]string, bool) {
	if set.defaultState == MatchMatched {
		return existing, false
	}
	candIDs := make([]string, 0, len(set.docs))
	for docID, out := range set.docs {
		if out.state != MatchNotMatched {
			candIDs = append(candIDs, docID)
		}
	}
	return candIDs, true
}

func (s *Service) evalAnd(ctx context.Context, children []*Condition, scope searchScope) (evalSet, error) {
	// Multi-phase query planning:
	// Phase 1: fast structured predicates (FactKey / ContentHash) narrow candidates first.
	// Phase 2: positive vector predicates run over narrowed candidates (exact cosine, zero ANN recall loss).
	// Phase 3: NOT branches run over further narrowed candidates.
	var fastPos, vecPos, negChildren []*Condition
	for _, ch := range children {
		switch {
		case ch.Not != nil:
			negChildren = append(negChildren, ch)
		case containsVectorCondition(ch):
			vecPos = append(vecPos, ch)
		default:
			fastPos = append(fastPos, ch)
		}
	}

	var accumulated []evalSet
	curScope := scope

	if len(fastPos) > 0 {
		var fastCombined evalSet
		if canPushdownStructuralAndSQL(fastPos, curScope) && (s.scalarIdx == nil || s.scalarIdx.snap.Load() == nil) {
			var err error
			fastCombined, err = s.evalStructuralAndSQL(ctx, fastPos, curScope)
			if err != nil {
				return evalSet{}, err
			}
		} else {
			fastSets, err := s.evalChildrenParallel(ctx, fastPos, curScope)
			if err != nil {
				return evalSet{}, err
			}
			fastCombined = combineAndSets(fastSets, curScope.exactFilterOnly, curScope.idsOnly)
		}
		if fastCombined.defaultState == MatchNotMatched || (len(fastCombined.docs) == 0 && fastCombined.defaultState != MatchMatched) {
			return fastCombined, nil
		}
		accumulated = append(accumulated, fastCombined)
		if candIDs, narrowed := narrowCandidateDocIDs(fastCombined, curScope.candidateDocIDs); narrowed {
			if len(candIDs) == 0 {
				return fastCombined, nil
			}
			curScope.candidateDocIDs = candIDs
		}
	}

	if (len(vecPos) > 0 || len(negChildren) > 0) && curScope.asOf == nil {
		prefetchConds := make([]*Condition, 0, len(vecPos)+len(negChildren))
		prefetchConds = append(prefetchConds, vecPos...)
		prefetchConds = append(prefetchConds, negChildren...)
		if len(curScope.candidateDocIDs) > 0 && len(curScope.candidateDocIDs) <= smallCandidateCutoff {
			if err := s.prefetchSmallCandidateVectors(ctx, prefetchConds, &curScope); err != nil {
				return evalSet{}, err
			}
		} else {
			if err := s.prefetchMatchedFactTexts(ctx, prefetchConds, &curScope); err != nil {
				return evalSet{}, err
			}
			// Hybrid dense CSR fast path: when Phase 1 structural filters narrowed
			// candidates and the remaining children are all vector/NOT subtrees,
			// evaluate them in one dense CSR pass instead of per-leaf Go maps.
			if curScope.idsOnly && s.postingsIdx != nil && isPureVectorConditionTree(&Condition{And: prefetchConds}) {
				if snap, syncErr := s.postingsIdx.Sync(ctx); syncErr == nil && snap != nil {
					remCond := &Condition{And: prefetchConds}
					if len(prefetchConds) == 1 {
						remCond = prefetchConds[0]
					}
					remSet := snap.EvalTreeToEvalSet(remCond, curScope.prefetchedVecs, curScope)
					accumulated = append(accumulated, remSet)
					return combineAndSets(accumulated, curScope.exactFilterOnly, curScope.idsOnly), nil
				}
			}
		}
	}

	if len(vecPos) > 0 {
		vecSets, err := s.evalChildrenParallel(ctx, vecPos, curScope)
		if err != nil {
			return evalSet{}, err
		}
		accumulated = append(accumulated, vecSets...)
		posCombined := combineAndSets(accumulated, curScope.exactFilterOnly, curScope.idsOnly)
		if posCombined.defaultState == MatchNotMatched || (len(posCombined.docs) == 0 && posCombined.defaultState != MatchMatched) {
			return posCombined, nil
		}
		accumulated = []evalSet{posCombined}
		if len(negChildren) > 0 {
			if candIDs, narrowed := narrowCandidateDocIDs(posCombined, curScope.candidateDocIDs); narrowed {
				if len(candIDs) == 0 {
					return posCombined, nil
				}
				curScope.candidateDocIDs = candIDs
			}
		}
	}

	if len(negChildren) > 0 {
		negSets, err := s.evalChildrenParallel(ctx, negChildren, curScope)
		if err != nil {
			return evalSet{}, err
		}
		accumulated = append(accumulated, negSets...)
	}

	return combineAndSets(accumulated, curScope.exactFilterOnly, curScope.idsOnly), nil
}

func combineAndSets(childSets []evalSet, exactFilterOnly, idsOnly bool) evalSet {
	if len(childSets) == 1 {
		return childSets[0]
	}

	defaultCombined := MatchMatched
	smallestIdx := -1
	for i, cs := range childSets {
		defaultCombined = kleeneAnd(defaultCombined, cs.defaultState)
		if cs.defaultState != MatchMatched {
			if smallestIdx == -1 || len(cs.docs) < len(childSets[smallestIdx].docs) {
				smallestIdx = i
			}
		}
	}

	// Fast intersection path when only fully-matched documents are needed:
	// iterate only the smallest non-default-matched childSet instead of taking
	// the union of all children (O(min |S_i|) vs O(sum |S_i|)).
	if exactFilterOnly && smallestIdx >= 0 {
		driver := childSets[smallestIdx]
		res := make(map[string]evalOutcome, len(driver.docs))
		for docID, driverOut := range driver.docs {
			if driverOut.state != MatchMatched {
				continue
			}
			var scoreSum float64
			var scoreCount int
			var posMatches int
			var matches []MatchedEvidence
			matched := true

			for _, cs := range childSets {
				out, ok := cs.docs[docID]
				if !ok {
					if cs.defaultState != MatchMatched {
						matched = false
						break
					}
					continue
				}
				if out.state != MatchMatched {
					matched = false
					break
				}
				if out.score > 0 {
					scoreSum += out.score
					scoreCount++
				}
				posMatches += out.positiveMatches
				if !idsOnly && len(out.matches) > 0 {
					matches = append(matches, out.matches...)
				}
			}
			if !matched {
				continue
			}
			score := 1.0
			if scoreCount > 0 {
				score = scoreSum / float64(scoreCount)
			}
			res[docID] = evalOutcome{
				state:           MatchMatched,
				score:           score,
				positiveMatches: posMatches,
				matches:         matches,
			}
		}
		return evalSet{docs: res, defaultState: defaultCombined}
	}

	docIDs := make(map[string]struct{})
	for _, cs := range childSets {
		for id := range cs.docs {
			docIDs[id] = struct{}{}
		}
	}

	res := make(map[string]evalOutcome, len(docIDs))
	for docID := range docIDs {
		combined := MatchMatched
		var scoreSum float64
		var scoreCount int
		var posMatches int
		var matches []MatchedEvidence

		for _, cs := range childSets {
			out, ok := cs.docs[docID]
			if !ok {
				out = evalOutcome{state: cs.defaultState}
				if cs.defaultState == MatchMatched {
					// Complemented NOT child did not match this document; do not dilute positive vector scores.
					combined = kleeneAnd(combined, MatchMatched)
					continue
				}
			}
			combined = kleeneAnd(combined, out.state)
			if out.state == MatchMatched && out.score > 0 {
				scoreSum += out.score
				scoreCount++
			}
			posMatches += out.positiveMatches
			if !idsOnly && len(out.matches) > 0 {
				matches = append(matches, out.matches...)
			}
		}
		if combined == MatchNotMatched {
			posMatches = 0
		}
		score := 0.0
		if combined == MatchMatched {
			if scoreCount > 0 {
				score = scoreSum / float64(scoreCount)
			} else {
				score = 1.0
			}
		} else if scoreCount > 0 && combined != MatchNotMatched {
			score = scoreSum / float64(scoreCount)
		}
		res[docID] = evalOutcome{
			state:           combined,
			score:           score,
			positiveMatches: posMatches,
			matches:         matches,
		}
	}
	return evalSet{docs: res, defaultState: defaultCombined}
}

func (s *Service) evalOr(ctx context.Context, children []*Condition, scope searchScope) (evalSet, error) {
	if scope.asOf == nil {
		if len(scope.candidateDocIDs) > 0 && len(scope.candidateDocIDs) <= smallCandidateCutoff {
			if err := s.prefetchSmallCandidateVectors(ctx, children, &scope); err != nil {
				return evalSet{}, err
			}
		} else {
			if err := s.prefetchMatchedFactTexts(ctx, children, &scope); err != nil {
				return evalSet{}, err
			}
		}
	}
	childSets, err := s.evalChildrenParallel(ctx, children, scope)
	if err != nil {
		return evalSet{}, err
	}

	docIDs := make(map[string]struct{})
	defaultCombined := MatchNotMatched
	for _, cs := range childSets {
		defaultCombined = kleeneOr(defaultCombined, cs.defaultState)
		for id := range cs.docs {
			docIDs[id] = struct{}{}
		}
	}

	res := make(map[string]evalOutcome, len(docIDs))
	for docID := range docIDs {
		combined := MatchNotMatched
		maxScore := 0.0
		maxPosMatches := 0
		var matches []MatchedEvidence

		for _, cs := range childSets {
			out, ok := cs.docs[docID]
			if !ok {
				out = evalOutcome{state: cs.defaultState}
				if cs.defaultState == MatchMatched {
					out.score = 1.0
				}
			}
			combined = kleeneOr(combined, out.state)
			if out.state == MatchMatched && out.score > maxScore {
				maxScore = out.score
			}
			// Violated (not_matched) OR branches must not leak partial positive matches into valid branches.
			if out.state != MatchNotMatched {
				if out.positiveMatches > maxPosMatches {
					maxPosMatches = out.positiveMatches
				}
				if out.state == MatchUnknown && out.score > maxScore {
					maxScore = out.score
				}
			}
			if !scope.idsOnly && len(out.matches) > 0 {
				matches = append(matches, out.matches...)
			}
		}
		if combined == MatchNotMatched {
			maxPosMatches = 0
			maxScore = 0
		}
		res[docID] = evalOutcome{
			state:           combined,
			score:           maxScore,
			positiveMatches: maxPosMatches,
			matches:         matches,
		}
	}
	return evalSet{docs: res, defaultState: defaultCombined}, nil
}

func (s *Service) evalNot(ctx context.Context, child *Condition, scope searchScope) (evalSet, error) {
	childScope := scope
	childScope.exactFilterOnly = false

	cs, err := s.evalCondition(ctx, child, childScope)
	if err != nil {
		return evalSet{}, err
	}

	negate := kleeneNot
	if scope.notMode == NotModeExclude {
		negate = excludeNot
	}

	res := make(map[string]evalOutcome, len(cs.docs))
	for docID, out := range cs.docs {
		neg := negate(out.state)
		score := 0.0
		if neg == MatchMatched {
			score = 1.0
		}
		var matches []MatchedEvidence
		if !scope.idsOnly {
			matches = out.matches
		}
		res[docID] = evalOutcome{
			state:           neg,
			score:           score,
			positiveMatches: 0, // Negations never count as positive matches for include_partial.
			matches:         matches,
		}
	}
	return evalSet{
		docs:         res,
		defaultState: negate(cs.defaultState),
	}, nil
}

// Kleene 3-valued logic truth tables (matches docs/ARCHITECTURE.md):
// NOT(unknown) = unknown.
func kleeneNot(a MatchState) MatchState {
	switch a {
	case MatchMatched:
		return MatchNotMatched
	case MatchNotMatched:
		return MatchMatched
	default:
		return MatchUnknown
	}
}

// excludeNot implements set-complement negation: only matched documents are excluded.
func excludeNot(a MatchState) MatchState {
	if a == MatchMatched {
		return MatchNotMatched
	}
	return MatchMatched
}

func kleeneAnd(a, b MatchState) MatchState {
	if a == MatchNotMatched || b == MatchNotMatched {
		return MatchNotMatched
	}
	if a == MatchMatched && b == MatchMatched {
		return MatchMatched
	}
	return MatchUnknown
}

func kleeneOr(a, b MatchState) MatchState {
	if a == MatchMatched || b == MatchMatched {
		return MatchMatched
	}
	if a == MatchNotMatched && b == MatchNotMatched {
		return MatchNotMatched
	}
	return MatchUnknown
}

func (s *Service) evalFactPredicate(ctx context.Context, c *Condition, scope searchScope) (evalSet, error) {
	if scope.idsOnly && scope.asOf == nil && s.scalarIdx != nil {
		if snap, err := s.scalarIdx.TrySync(ctx); err == nil && snap != nil {
			return snap.EvalFactPredicateIDsOnly(c, scope), nil
		}
	}

	op := strings.ToLower(strings.TrimSpace(c.Op))
	if op == "" {
		op = "eq"
	}

	unit := strings.TrimSpace(c.Unit)
	convFactors := resolveUnitConversions(scope.unitConversions, unit)
	fallbackKeys := normalizeSelectorList(c.FallbackFactKeys)
	hasFallbacks := len(fallbackKeys) > 0
	useUnitAwareEval := unit != "" && len(convFactors) > 0
	useGroupedEval := useUnitAwareEval || hasFallbacks

	var (
		clauses []string
		args    []any
	)
	addArg := func(v any) string {
		args = append(args, v)
		return fmt.Sprintf("$%d", len(args))
	}

	if hasFallbacks {
		allKeys := make([]string, 0, 1+len(fallbackKeys))
		allKeys = append(allKeys, c.FactKey)
		for _, k := range fallbackKeys {
			if k != c.FactKey {
				allKeys = append(allKeys, k)
			}
		}
		clauses = append(clauses, "df.fact_key = ANY("+addArg(allKeys)+"::text[])")
	} else {
		clauses = append(clauses, "df.fact_key = "+addArg(c.FactKey))
	}

	useCandHashJoin := len(scope.candidateDocIDs) > smallCandidateCutoff
	needDocJoin := len(scope.sources) > 0
	var candCTE string
	if useCandHashJoin {
		candWhere := "d.deleted_at IS NULL"
		if scope.asOf != nil {
			candWhere = "TRUE"
		}
		if len(scope.sources) > 0 {
			candWhere += " AND d.source = ANY(" + addArg(scope.sources) + "::text[])"
		}
		candCTE = `WITH cand AS MATERIALIZED (
			SELECT d.id AS document_id
			FROM unnest(` + addArg(scope.candidateDocIDs) + `::text[]) AS u(document_id)
			JOIN documents d ON d.id = u.document_id
			WHERE ` + candWhere + `
		) `
	} else {
		if needDocJoin {
			clauses = append(clauses, "d.source = ANY("+addArg(scope.sources)+"::text[])")
		}
		if len(scope.candidateDocIDs) > 0 {
			clauses = append(clauses, "df.document_id = ANY("+addArg(scope.candidateDocIDs)+"::text[])")
		}
	}

	if useUnitAwareEval {
		allowedUnits := make([]string, 0, 1+len(convFactors))
		allowedUnits = append(allowedUnits, strings.ToLower(unit))
		for fromUnit := range convFactors {
			allowedUnits = append(allowedUnits, fromUnit)
		}
		clauses = append(clauses, "LOWER(df.value_unit) = ANY("+addArg(allowedUnits)+"::text[])")
	} else if unit != "" {
		clauses = append(clauses, "LOWER(df.value_unit) = LOWER("+addArg(unit)+")")
	}

	if scope.asOf != nil {
		asOfParam := addArg(*scope.asOf)
		clauses = append(clauses, "df.valid_from <= "+asOfParam)
		clauses = append(clauses, "(df.valid_to IS NULL OR df.valid_to > "+asOfParam+")")
	} else {
		if needDocJoin && !useCandHashJoin {
			clauses = append(clauses, "d.deleted_at IS NULL")
		}
		clauses = append(clauses, "df.valid_to IS NULL")
	}

	// Safe SQL pushdown when we only need matching documents (positive branch,
	// not inside NOT, and neither include_unknown nor include_partial is requested).
	if !useGroupedEval && scope.exactFilterOnly && c.Value != nil {
		if pushClause, ok := buildSQLValuePushdown(op, c.Value, addArg); ok {
			clauses = append(clauses, "df.polarity = 'positive'")
			clauses = append(clauses, pushClause)
		}
	}

	var query string
	if useCandHashJoin {
		query = candCTE + `,
		matched_facts AS MATERIALIZED (
			SELECT df.id, df.document_id, df.fact_key, df.polarity,
			       df.value_text, df.value_num, df.value_bool, df.value_unit, df.confidence
			FROM document_facts df
			WHERE ` + strings.Join(clauses, "\n			  AND ") + `
		)
		SELECT mf.id, mf.document_id, mf.fact_key, mf.polarity,
		       mf.value_text, mf.value_num, mf.value_bool, mf.value_unit, mf.confidence
		FROM matched_facts mf
		JOIN cand ON cand.document_id = mf.document_id`
	} else if needDocJoin {
		query = `
		SELECT df.id, df.document_id, df.fact_key, df.polarity,
		       df.value_text, df.value_num, df.value_bool, df.value_unit, df.confidence
		FROM document_facts df
		JOIN documents d ON d.id = df.document_id
		WHERE ` + strings.Join(clauses, "\n		  AND ")
	} else {
		query = `
		SELECT df.id, df.document_id, df.fact_key, df.polarity,
		       df.value_text, df.value_num, df.value_bool, df.value_unit, df.confidence
		FROM document_facts df
		WHERE ` + strings.Join(clauses, "\n		  AND ")
	}

	rows, err := s.pool.Query(ctx, query, args...)
	if err != nil {
		return evalSet{}, fmt.Errorf("query facts for %s: %w", c.FactKey, err)
	}
	defer rows.Close()

	type scannedFact struct {
		id         int64
		factKey    string
		polarity   string
		valText    *string
		valNum     *float64
		valBool    *bool
		valUnit    *string
		confidence float64
	}

	applyRow := func(res map[string]evalOutcome, docID string, row scannedFact, effectiveNum *float64) {
		satisfied := matchFactValue(op, c.Value, row.valText, effectiveNum, row.valBool)
		var state MatchState
		if satisfied {
			if Polarity(row.polarity) == PolarityNegative {
				state = MatchNotMatched
			} else {
				state = MatchMatched
			}
		} else {
			if Polarity(row.polarity) == PolarityNegative {
				// A negative fact for a different value does not decide this predicate.
				return
			}
			state = MatchNotMatched
		}

		var ev MatchedEvidence
		if !scope.idsOnly {
			ev = MatchedEvidence{
				FactID:   row.id,
				FactKey:  row.factKey,
				Polarity: Polarity(row.polarity),
				State:    state,
			}
			if row.valText != nil {
				ev.ValueText = *row.valText
			} else if effectiveNum != nil {
				ev.ValueText = formatNumericEvidence(row.factKey, *effectiveNum, row.valUnit)
			} else if row.valBool != nil {
				ev.ValueText = fmt.Sprintf("%s: %t", row.factKey, *row.valBool)
			}
		}

		prev, exists := res[docID]
		if !exists {
			score := 0.0
			pos := 0
			if state == MatchMatched {
				score = row.confidence
				pos = 1
			}
			var matches []MatchedEvidence
			if !scope.idsOnly {
				matches = []MatchedEvidence{ev}
			}
			res[docID] = evalOutcome{state: state, score: score, positiveMatches: pos, matches: matches}
			return
		}

		// Positive match wins over non-matching sibling facts for multi-valued keys (e.g., features).
		if state == MatchMatched {
			prev.state = MatchMatched
			prev.positiveMatches = 1
			if row.confidence > prev.score {
				prev.score = row.confidence
			}
		}
		if !scope.idsOnly {
			prev.matches = append(prev.matches, ev)
		}
		res[docID] = prev
	}

	res := make(map[string]evalOutcome)
	if !useGroupedEval {
		for rows.Next() {
			var (
				docID string
				row   scannedFact
			)
			if err := rows.Scan(&row.id, &docID, &row.factKey, &row.polarity, &row.valText, &row.valNum, &row.valBool, &row.valUnit, &row.confidence); err != nil {
				return evalSet{}, err
			}
			if unit != "" && (row.valUnit == nil || !strings.EqualFold(*row.valUnit, unit)) {
				continue
			}
			applyRow(res, docID, row, row.valNum)
		}
		if err := rows.Err(); err != nil {
			return evalSet{}, err
		}
		return evalSet{docs: res, defaultState: MatchUnknown}, nil
	}

	byDoc := make(map[string][]scannedFact)
	for rows.Next() {
		var (
			docID string
			row   scannedFact
		)
		if err := rows.Scan(&row.id, &docID, &row.factKey, &row.polarity, &row.valText, &row.valNum, &row.valBool, &row.valUnit, &row.confidence); err != nil {
			return evalSet{}, err
		}
		byDoc[docID] = append(byDoc[docID], row)
	}
	if err := rows.Err(); err != nil {
		return evalSet{}, err
	}

	targetUnitLower := strings.ToLower(unit)
	for docID, docRows := range byDoc {
		hasCanonical := false
		if hasFallbacks {
			for _, r := range docRows {
				if r.factKey == c.FactKey {
					hasCanonical = true
					break
				}
			}
		}
		if !useUnitAwareEval {
			for _, r := range docRows {
				if hasCanonical && r.factKey != c.FactKey {
					continue
				}
				if unit != "" && (r.valUnit == nil || !strings.EqualFold(*r.valUnit, unit)) {
					continue
				}
				applyRow(res, docID, r, r.valNum)
			}
			continue
		}
		var nativeRows, convertedRows []scannedFact
		for _, r := range docRows {
			if hasCanonical && r.factKey != c.FactKey {
				continue
			}
			if r.valUnit == nil {
				continue
			}
			u := strings.ToLower(strings.TrimSpace(*r.valUnit))
			if u == targetUnitLower {
				nativeRows = append(nativeRows, r)
			} else if _, ok := convFactors[u]; ok {
				convertedRows = append(convertedRows, r)
			}
		}
		if len(nativeRows) > 0 {
			for _, r := range nativeRows {
				applyRow(res, docID, r, r.valNum)
			}
			continue
		}
		for _, r := range convertedRows {
			if r.valNum == nil {
				continue
			}
			u := strings.ToLower(strings.TrimSpace(*r.valUnit))
			converted := *r.valNum * convFactors[u]
			applyRow(res, docID, r, &converted)
		}
	}
	return evalSet{docs: res, defaultState: MatchUnknown}, nil
}

func buildSQLValuePushdown(op string, target any, addArg func(any) string) (string, bool) {
	const eps = 1e-9
	switch t := target.(type) {
	case float64:
		return buildSQLFloatPushdown(op, t, eps, addArg)
	case int:
		return buildSQLFloatPushdown(op, float64(t), eps, addArg)
	case int64:
		return buildSQLFloatPushdown(op, float64(t), eps, addArg)
	case bool:
		if op == "eq" {
			return "df.value_bool = " + addArg(t), true
		}
		return "", false
	case string:
		norm := strings.ToLower(strings.TrimSpace(t))
		switch op {
		case "eq":
			return "LOWER(btrim(df.value_text)) = " + addArg(norm), true
		case "contains":
			return "POSITION(" + addArg(norm) + " IN LOWER(btrim(df.value_text))) > 0", true
		default:
			return "", false
		}
	case []any, []string, []float64, []int:
		if op != "in" {
			return "", false
		}
		strVals, numVals := extractInTargets(target)
		if len(strVals) > 0 && len(numVals) == 0 {
			return "LOWER(btrim(df.value_text)) = ANY(" + addArg(strVals) + "::text[])", true
		}
		if len(numVals) > 0 && len(strVals) == 0 {
			return "df.value_num = ANY(" + addArg(numVals) + "::float8[])", true
		}
		return "", false
	default:
		return "", false
	}
}

func buildSQLFloatPushdown(op string, target, eps float64, addArg func(any) string) (string, bool) {
	switch op {
	case "eq":
		return fmt.Sprintf("df.value_num BETWEEN %s AND %s", addArg(target-eps), addArg(target+eps)), true
	case "gt":
		return "df.value_num > " + addArg(target), true
	case "gte":
		return "df.value_num >= " + addArg(target-eps), true
	case "lt":
		return "df.value_num < " + addArg(target), true
	case "lte":
		return "df.value_num <= " + addArg(target+eps), true
	default:
		return "", false
	}
}

func extractInTargets(target any) (strs []string, nums []float64) {
	switch arr := target.(type) {
	case []string:
		for _, s := range arr {
			strs = append(strs, strings.ToLower(strings.TrimSpace(s)))
		}
	case []float64:
		nums = append(nums, arr...)
	case []int:
		for _, n := range arr {
			nums = append(nums, float64(n))
		}
	case []any:
		for _, item := range arr {
			switch v := item.(type) {
			case string:
				strs = append(strs, strings.ToLower(strings.TrimSpace(v)))
			case float64:
				nums = append(nums, v)
			case int:
				nums = append(nums, float64(v))
			case int64:
				nums = append(nums, float64(v))
			}
		}
	}
	return strs, nums
}

func matchFactValue(op string, target any, valText *string, valNum *float64, valBool *bool) bool {
	if target == nil {
		return true
	}
	if op == "in" {
		strs, nums := extractInTargets(target)
		if valText != nil && len(strs) > 0 {
			a := strings.ToLower(strings.TrimSpace(*valText))
			for _, s := range strs {
				if a == s {
					return true
				}
			}
		}
		if valNum != nil && len(nums) > 0 {
			for _, n := range nums {
				if compareFloat("eq", *valNum, n) {
					return true
				}
			}
		}
		return false
	}

	switch t := target.(type) {
	case float64:
		if valNum == nil {
			return false
		}
		return compareFloat(op, *valNum, t)
	case int:
		if valNum == nil {
			return false
		}
		return compareFloat(op, *valNum, float64(t))
	case int64:
		if valNum == nil {
			return false
		}
		return compareFloat(op, *valNum, float64(t))
	case bool:
		if valBool == nil {
			return false
		}
		if op == "neq" {
			return *valBool != t
		}
		return *valBool == t
	case string:
		if valText == nil {
			return false
		}
		a := strings.ToLower(strings.TrimSpace(*valText))
		b := strings.ToLower(strings.TrimSpace(t))
		switch op {
		case "neq":
			return a != b
		case "contains":
			return strings.Contains(a, b)
		default:
			return a == b
		}
	default:
		return false
	}
}

func compareFloat(op string, a, b float64) bool {
	const eps = 1e-9
	switch op {
	case "eq":
		return math.Abs(a-b) <= eps
	case "neq":
		return math.Abs(a-b) > eps
	case "gt":
		return a > b
	case "gte":
		return a >= b-eps
	case "lt":
		return a < b
	case "lte":
		return a <= b+eps
	default:
		return math.Abs(a-b) <= eps
	}
}

func (s *Service) evalVector(ctx context.Context, v *VectorPredicate, scope searchScope) (evalSet, error) {
	if strings.TrimSpace(v.Model) == "" || len(v.Vector) == 0 {
		return evalSet{}, fmt.Errorf("%w: vector.model and vector.vector are required", ErrInvalidInput)
	}
	kind := strings.TrimSpace(v.TargetKind)
	if kind == "" {
		kind = "fact"
	}
	if kind != "fact" {
		return evalSet{}, fmt.Errorf("%w: unsupported vector target_kind %q (only \"fact\" is supported)", ErrInvalidInput, v.TargetKind)
	}
	if scope.prefetchedVecEval != nil {
		if pre, ok := scope.prefetchedVecEval[vecEvalKey(v)]; ok {
			return pre, nil
		}
	}
	dims := int32(len(v.Vector))
	if scope.asOf == nil && scope.prefetchedVecs != nil {
		if matched, ok := scope.prefetchedVecs[vecTextCacheKey(v.Model, dims, v.MinSimilarity, v.Vector)]; ok {
			return s.evalVectorFromPrefetched(ctx, v, matched, scope)
		}
	}
	vecStr := FormatVector(v.Vector)
	factKeys := normalizeSelectorList(v.FactKeys)
	factKeyPrefix := strings.TrimSpace(v.FactKeyPrefix)

	var asOf pgtype.Timestamptz
	if scope.asOf != nil {
		asOf = pgtype.Timestamptz{Time: scope.asOf.UTC(), Valid: true}
	}

	res := make(map[string]evalOutcome)
	type factSimRow struct {
		documentID     string
		documentFactID int64
		hasFactID      bool
		factKey        string
		polarity       string
		valueText      string
		similarity     float64
	}
	var simRows []factSimRow

	if len(scope.candidateDocIDs) > 0 && len(scope.candidateDocIDs) <= 500 {
		// Exact cosine similarity over unique fact texts belonging to a small candidate set.
		rows, err := s.queries.SearchFactEmbeddingsForSmallCandidates(ctx, db.SearchFactEmbeddingsForSmallCandidatesParams{
			QueryVector:   vecStr,
			Model:         v.Model,
			Dims:          dims,
			DocumentIds:   scope.candidateDocIDs,
			Sources:       scope.sources,
			FactKeys:      factKeys,
			FactKeyPrefix: factKeyPrefix,
			AsOf:          asOf,
			MinSimilarity: v.MinSimilarity,
		})
		if err != nil {
			return evalSet{}, fmt.Errorf("search fact embeddings (small candidates): %w", err)
		}
		simRows = make([]factSimRow, 0, len(rows))
		for _, r := range rows {
			if !r.DocumentID.Valid {
				continue
			}
			simRows = append(simRows, factSimRow{
				documentID:     r.DocumentID.String,
				documentFactID: r.DocumentFactID.Int64,
				hasFactID:      r.DocumentFactID.Valid,
				factKey:        r.FactKey,
				polarity:       r.Polarity,
				valueText:      r.ValueText.String,
				similarity:     r.Similarity,
			})
		}
	} else if len(scope.candidateDocIDs) > 0 {
		// Exact parallel cosine similarity over deduplicated halfvec fact_embedding_cache
		// joined to a large candidate set (no top-K truncation).
		tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{AccessMode: pgx.ReadOnly})
		if err != nil {
			return evalSet{}, fmt.Errorf("begin vector search tx: %w", err)
		}
		defer tx.Rollback(ctx)
		if _, err := tx.Exec(ctx, "SET LOCAL jit = off; SET LOCAL parallel_setup_cost = 0; SET LOCAL parallel_tuple_cost = 0;"); err != nil {
			return evalSet{}, fmt.Errorf("configure parallel vector scan: %w", err)
		}
		rows, err := s.queries.WithTx(tx).SearchFactEmbeddingsForDocuments(ctx, db.SearchFactEmbeddingsForDocumentsParams{
			QueryVector:   vecStr,
			Model:         v.Model,
			Dims:          dims,
			DocumentIds:   scope.candidateDocIDs,
			Sources:       scope.sources,
			FactKeys:      factKeys,
			FactKeyPrefix: factKeyPrefix,
			AsOf:          asOf,
			MinSimilarity: v.MinSimilarity,
		})
		if err != nil {
			return evalSet{}, fmt.Errorf("search fact embeddings (exact candidates): %w", err)
		}
		simRows = make([]factSimRow, 0, len(rows))
		for _, r := range rows {
			if !r.DocumentID.Valid {
				continue
			}
			simRows = append(simRows, factSimRow{
				documentID:     r.DocumentID.String,
				documentFactID: r.DocumentFactID.Int64,
				hasFactID:      r.DocumentFactID.Valid,
				factKey:        r.FactKey,
				polarity:       r.Polarity,
				valueText:      r.ValueText.String,
				similarity:     r.Similarity,
			})
		}
	} else if dims == 768 {
		// Exact parallel threshold scan over deduplicated 768d halfvec fact_embedding_cache
		// with no top-K truncation so broad concepts and NOT predicates keep 100% recall.
		tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{AccessMode: pgx.ReadOnly})
		if err != nil {
			return evalSet{}, fmt.Errorf("begin vector search tx: %w", err)
		}
		defer tx.Rollback(ctx)
		if _, err := tx.Exec(ctx, "SET LOCAL jit = off; SET LOCAL parallel_setup_cost = 0; SET LOCAL parallel_tuple_cost = 0;"); err != nil {
			return evalSet{}, fmt.Errorf("configure parallel vector scan: %w", err)
		}
		rows, err := s.queries.WithTx(tx).SearchFactEmbeddings768(ctx, db.SearchFactEmbeddings768Params{
			QueryVector:   vecStr,
			Model:         v.Model,
			Sources:       scope.sources,
			FactKeys:      factKeys,
			FactKeyPrefix: factKeyPrefix,
			AsOf:          asOf,
			MinSimilarity: v.MinSimilarity,
		})
		if err != nil {
			return evalSet{}, fmt.Errorf("search fact embeddings (768d): %w", err)
		}
		simRows = make([]factSimRow, 0, len(rows))
		for _, r := range rows {
			if !r.DocumentID.Valid {
				continue
			}
			simRows = append(simRows, factSimRow{
				documentID:     r.DocumentID.String,
				documentFactID: r.DocumentFactID.Int64,
				hasFactID:      r.DocumentFactID.Valid,
				factKey:        r.FactKey,
				polarity:       r.Polarity,
				valueText:      r.ValueText.String,
				similarity:     r.Similarity,
			})
		}
	} else {
		tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{AccessMode: pgx.ReadOnly})
		if err != nil {
			return evalSet{}, fmt.Errorf("begin vector search tx: %w", err)
		}
		defer tx.Rollback(ctx)
		if _, err := tx.Exec(ctx, "SET LOCAL jit = off; SET LOCAL parallel_setup_cost = 0; SET LOCAL parallel_tuple_cost = 0;"); err != nil {
			return evalSet{}, fmt.Errorf("configure parallel vector scan: %w", err)
		}
		rows, err := s.queries.WithTx(tx).SearchFactEmbeddings(ctx, db.SearchFactEmbeddingsParams{
			QueryVector:   vecStr,
			Model:         v.Model,
			Dims:          dims,
			Sources:       scope.sources,
			FactKeys:      factKeys,
			FactKeyPrefix: factKeyPrefix,
			AsOf:          asOf,
			MinSimilarity: v.MinSimilarity,
		})
		if err != nil {
			return evalSet{}, fmt.Errorf("search fact embeddings: %w", err)
		}
		simRows = make([]factSimRow, 0, len(rows))
		for _, r := range rows {
			if !r.DocumentID.Valid {
				continue
			}
			simRows = append(simRows, factSimRow{
				documentID:     r.DocumentID.String,
				documentFactID: r.DocumentFactID.Int64,
				hasFactID:      r.DocumentFactID.Valid,
				factKey:        r.FactKey,
				polarity:       r.Polarity,
				valueText:      r.ValueText.String,
				similarity:     r.Similarity,
			})
		}
	}

	for _, r := range simRows {
		sim := r.similarity
		state := MatchMatched
		if Polarity(r.polarity) == PolarityNegative {
			state = MatchNotMatched
		}
		var ev MatchedEvidence
		if !scope.idsOnly {
			ev = MatchedEvidence{
				FactKey:    r.factKey,
				Polarity:   Polarity(r.polarity),
				State:      state,
				Similarity: &sim,
				ValueText:  r.valueText,
			}
			if r.hasFactID {
				ev.FactID = r.documentFactID
			}
		}
		prev, exists := res[r.documentID]
		if !exists {
			score := 0.0
			pos := 0
			if state == MatchMatched {
				score = sim
				pos = 1
			}
			var matches []MatchedEvidence
			if !scope.idsOnly {
				matches = []MatchedEvidence{ev}
			}
			res[r.documentID] = evalOutcome{state: state, score: score, positiveMatches: pos, matches: matches}
		} else {
			if state == MatchMatched {
				if prev.state != MatchMatched || sim > prev.score {
					prev.state = MatchMatched
					prev.score = sim
					prev.positiveMatches = 1
					if !scope.idsOnly {
						prev.matches = []MatchedEvidence{ev}
					}
				}
			} else if !scope.idsOnly && prev.state != MatchMatched {
				prevSim := -1.0
				if len(prev.matches) > 0 && prev.matches[0].Similarity != nil {
					prevSim = *prev.matches[0].Similarity
				}
				if sim > prevSim {
					prev.matches = []MatchedEvidence{ev}
				}
			}
			res[r.documentID] = prev
		}
	}
	return evalSet{docs: res, defaultState: MatchUnknown}, nil
}

func (s *Service) evalContentHash(ctx context.Context, hash string, scope searchScope) (evalSet, error) {
	rows, err := s.queries.FindDocumentsByContentHash(ctx, hash)
	if err != nil {
		return evalSet{}, fmt.Errorf("find documents by content hash: %w", err)
	}
	var candSet map[string]struct{}
	if len(scope.candidateDocIDs) > 0 {
		candSet = make(map[string]struct{}, len(scope.candidateDocIDs))
		for _, id := range scope.candidateDocIDs {
			candSet[id] = struct{}{}
		}
	}
	res := make(map[string]evalOutcome, len(rows))
	for _, r := range rows {
		if len(scope.sources) > 0 && !containsExact(scope.sources, r.Source) {
			continue
		}
		if candSet != nil {
			if _, ok := candSet[r.DocumentID]; !ok {
				continue
			}
		}
		var matches []MatchedEvidence
		if !scope.idsOnly {
			matches = []MatchedEvidence{{
				FactKey:     "content_hash",
				ValueText:   hash,
				ContentHash: hash,
				State:       MatchMatched,
			}}
		}
		res[r.DocumentID] = evalOutcome{
			state:           MatchMatched,
			score:           1.0,
			positiveMatches: 1,
			matches:         matches,
		}
	}
	return evalSet{docs: res, defaultState: MatchUnknown}, nil
}
