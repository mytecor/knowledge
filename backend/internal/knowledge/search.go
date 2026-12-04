package knowledge

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"

	"knowledge/backend/internal/db"
	"knowledge/backend/internal/llmclient"
)

const (
	defaultNLMinSimilarity = 0.65
	defaultNLTopK          = 200
)

type evalOutcome struct {
	state   MatchState
	score   float64
	matches []MatchedEvidence
}

// evalSet represents the per-document evaluation of a condition plus the implicit
// state for all documents in scope not explicitly listed in docs.
type evalSet struct {
	docs         map[string]evalOutcome
	defaultState MatchState
}

type searchScope struct {
	asOf            *time.Time
	source          string
	notMode         string
	candidateDocIDs []string
}

// Search evaluates a natural-language query (parsed via GLiNER2.5 + batch leaf
// embeddings) and/or a nested 3-valued boolean condition combining exact typed
// filters, spatial proximity (PostGIS), vector similarity (pgvector/HNSW),
// content hashes, collection scoping, and temporal as_of snapshots.
func (s *Service) Search(ctx context.Context, q SearchQuery) (*SearchResult, error) {
	if q.Limit <= 0 || q.Limit > 500 {
		q.Limit = 50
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

	scope := searchScope{
		asOf:    q.AsOf,
		source:  strings.TrimSpace(q.Source),
		notMode: notMode,
	}

	var parsedAST *QueryAST
	effectiveCond := q.Condition

	if rawQuery := strings.TrimSpace(q.Query); rawQuery != "" {
		if s.queryParser == nil {
			return nil, fmt.Errorf("natural-language query parser is not configured")
		}
		if s.queryEmbedder == nil || s.embeddingModel == "" {
			return nil, fmt.Errorf("query embedding pipeline is not configured")
		}

		var (
			ast          *QueryAST
			precomputed  map[string][]float32
			err          error
		)
		if gp, ok := s.queryParser.(*GLiNERQueryParser); ok {
			ast, precomputed, err = gp.ParseQueryWithVectors(ctx, rawQuery, nil, s)
		} else {
			ast, err = s.queryParser.ParseQuery(ctx, rawQuery)
		}
		if err != nil {
			return nil, err
		}
		parsedAST = ast

		leaves := ast.Leaves()
		vectors, err := s.embedQueryLeaves(ctx, leaves, precomputed)
		if err != nil {
			return nil, err
		}

		minSim := q.MinSimilarity
		if minSim <= 0 {
			minSim = defaultNLMinSimilarity
		}
		topK := q.TopK
		if topK <= 0 {
			topK = defaultNLTopK
		}

		nlCond, err := ast.ToCondition(vectors, s.embeddingModel, minSim, topK)
		if err != nil {
			return nil, err
		}

		if effectiveCond != nil {
			effectiveCond = &Condition{And: []*Condition{nlCond, effectiveCond}}
		} else {
			effectiveCond = nlCond
		}
	}

	if effectiveCond == nil {
		return s.listAllActiveDocuments(ctx, q, scope)
	}

	resultSet, err := s.evalCondition(ctx, effectiveCond, scope)
	if err != nil {
		return nil, err
	}

	hits := make([]SearchHit, 0, len(resultSet.docs))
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
			if out.state == MatchMatched || (q.IncludeUnknown && out.state == MatchUnknown) {
				hits = append(hits, SearchHit{
					DocumentID: docID,
					State:      out.state,
					Score:      out.score,
					Matches:    out.matches,
				})
			}
		}
	} else {
		for docID, out := range resultSet.docs {
			if out.state == MatchMatched || (q.IncludeUnknown && out.state == MatchUnknown) {
				hits = append(hits, SearchHit{
					DocumentID: docID,
					State:      out.state,
					Score:      out.score,
					Matches:    out.matches,
				})
			}
		}
	}

	sort.Slice(hits, func(i, j int) bool {
		if hits[i].State != hits[j].State {
			return hits[i].State == MatchMatched
		}
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].DocumentID < hits[j].DocumentID
	})

	total := len(hits)
	if q.Offset >= total {
		return &SearchResult{Total: total, ParsedQuery: parsedAST, Hits: []SearchHit{}}, nil
	}
	end := min(q.Offset+q.Limit, total)
	return &SearchResult{
		Total:       total,
		ParsedQuery: parsedAST,
		Hits:        hits[q.Offset:end],
	}, nil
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
		  AND ($1 = '' OR source = $1)
		ORDER BY id
	`, scope.source)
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
		  AND ($1 = '' OR source = $1)
		ORDER BY id
		LIMIT $2 OFFSET $3
	`, scope.source, q.Limit, q.Offset)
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
		  AND ($1 = '' OR source = $1)
	`, scope.source).Scan(&total); err != nil {
		return nil, err
	}
	return &SearchResult{Total: total, Hits: hits}, nil
}

func (s *Service) evalCondition(ctx context.Context, c *Condition, scope searchScope) (evalSet, error) {
	switch {
	case len(c.And) > 0:
		return s.evalAnd(ctx, c.And, scope)
	case len(c.Or) > 0:
		return s.evalOr(ctx, c.Or, scope)
	case c.Not != nil:
		return s.evalNot(ctx, c.Not, scope)
	case c.GeoNear != nil:
		return s.evalGeoNear(ctx, c.GeoNear, scope)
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

func (s *Service) evalAnd(ctx context.Context, children []*Condition, scope searchScope) (evalSet, error) {
	// Two-phase query planning: when AND combines positive branches with NOT branches,
	// evaluate positive branches first to narrow the candidate set, then run NOT branches
	// with exact candidate-scoped vector matching (avoiding ANN top_k recall false positives).
	var posChildren, negChildren []*Condition
	for _, ch := range children {
		if ch.Not != nil {
			negChildren = append(negChildren, ch)
		} else {
			posChildren = append(posChildren, ch)
		}
	}

	var childSets []evalSet
	if len(posChildren) > 0 && len(negChildren) > 0 {
		posSets, err := s.evalChildrenParallel(ctx, posChildren, scope)
		if err != nil {
			return evalSet{}, err
		}
		posCombined := combineAndSets(posSets)

		// Short-circuit if positive branches cannot match any documents (even as unknown).
		if posCombined.defaultState == MatchNotMatched || (len(posCombined.docs) == 0 && posCombined.defaultState != MatchMatched) {
			return posCombined, nil
		}

		// Narrow NOT evaluation to exact candidate IDs from positive branches when bounded.
		negScope := scope
		if posCombined.defaultState != MatchMatched {
			candIDs := make([]string, 0, len(posCombined.docs))
			for docID, out := range posCombined.docs {
				if out.state != MatchNotMatched {
					candIDs = append(candIDs, docID)
				}
			}
			if len(candIDs) == 0 {
				return posCombined, nil
			}
			negScope.candidateDocIDs = candIDs
		}

		negSets, err := s.evalChildrenParallel(ctx, negChildren, negScope)
		if err != nil {
			return evalSet{}, err
		}
		childSets = make([]evalSet, 0, 1+len(negSets))
		childSets = append(childSets, posCombined)
		childSets = append(childSets, negSets...)
	} else {
		var err error
		childSets, err = s.evalChildrenParallel(ctx, children, scope)
		if err != nil {
			return evalSet{}, err
		}
	}

	return combineAndSets(childSets), nil
}

func combineAndSets(childSets []evalSet) evalSet {
	docIDs := make(map[string]struct{})
	defaultCombined := MatchMatched
	for _, cs := range childSets {
		defaultCombined = kleeneAnd(defaultCombined, cs.defaultState)
		for id := range cs.docs {
			docIDs[id] = struct{}{}
		}
	}

	res := make(map[string]evalOutcome, len(docIDs))
	for docID := range docIDs {
		combined := MatchMatched
		var scoreSum float64
		var scoreCount int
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
			matches = append(matches, out.matches...)
		}
		score := 0.0
		if combined == MatchMatched {
			if scoreCount > 0 {
				score = scoreSum / float64(scoreCount)
			} else {
				score = 1.0
			}
		} else if scoreCount > 0 {
			score = scoreSum / float64(scoreCount)
		}
		res[docID] = evalOutcome{state: combined, score: score, matches: matches}
	}
	return evalSet{docs: res, defaultState: defaultCombined}
}

func (s *Service) evalOr(ctx context.Context, children []*Condition, scope searchScope) (evalSet, error) {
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
			matches = append(matches, out.matches...)
		}
		res[docID] = evalOutcome{state: combined, score: maxScore, matches: matches}
	}
	return evalSet{docs: res, defaultState: defaultCombined}, nil
}

func (s *Service) evalNot(ctx context.Context, child *Condition, scope searchScope) (evalSet, error) {
	cs, err := s.evalCondition(ctx, child, scope)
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
		res[docID] = evalOutcome{
			state:   neg,
			score:   score,
			matches: out.matches,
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
	op := strings.ToLower(strings.TrimSpace(c.Op))
	if op == "" {
		op = "eq"
	}

	var (
		query string
		args  []any
	)
	if scope.asOf != nil {
		query = `
			SELECT df.id, df.document_id, df.fact_key, df.fact_type, df.polarity,
			       df.value_text, df.value_num, df.value_bool, df.value_unit, df.confidence
			FROM document_facts df
			JOIN documents d ON d.id = df.document_id
			WHERE df.fact_key = $1
			  AND ($2 = '' OR d.source = $2)
			  AND df.valid_from <= $3
			  AND (df.valid_to IS NULL OR df.valid_to > $3)
		`
		args = []any{c.FactKey, scope.source, *scope.asOf}
	} else {
		query = `
			SELECT df.id, df.document_id, df.fact_key, df.fact_type, df.polarity,
			       df.value_text, df.value_num, df.value_bool, df.value_unit, df.confidence
			FROM document_facts df
			JOIN documents d ON d.id = df.document_id
			WHERE d.deleted_at IS NULL
			  AND ($2 = '' OR d.source = $2)
			  AND df.valid_to IS NULL
			  AND df.fact_key = $1
		`
		args = []any{c.FactKey, scope.source}
	}

	rows, err := s.pool.Query(ctx, query, args...)
	if err != nil {
		return evalSet{}, fmt.Errorf("query facts for %s: %w", c.FactKey, err)
	}
	defer rows.Close()

	res := make(map[string]evalOutcome)
	for rows.Next() {
		var (
			id         int64
			docID      string
			factKey    string
			factType   string
			polarity   string
			valText    *string
			valNum     *float64
			valBool    *bool
			valUnit    *string
			confidence float64
		)
		if err := rows.Scan(&id, &docID, &factKey, &factType, &polarity, &valText, &valNum, &valBool, &valUnit, &confidence); err != nil {
			return evalSet{}, err
		}
		if c.Unit != "" && (valUnit == nil || !strings.EqualFold(*valUnit, c.Unit)) {
			continue
		}

		satisfied := matchFactValue(op, c.Value, valText, valNum, valBool)
		var state MatchState
		if satisfied {
			if Polarity(polarity) == PolarityNegative {
				state = MatchNotMatched
			} else {
				state = MatchMatched
			}
		} else {
			if Polarity(polarity) == PolarityNegative {
				// A negative fact for a different value does not decide this predicate.
				continue
			}
			state = MatchNotMatched
		}

		ev := MatchedEvidence{
			FactID:   id,
			FactKey:  factKey,
			Polarity: Polarity(polarity),
			State:    state,
		}
		if valText != nil {
			ev.ValueText = *valText
		}

		prev, exists := res[docID]
		if !exists {
			score := 0.0
			if state == MatchMatched {
				score = confidence
			}
			res[docID] = evalOutcome{state: state, score: score, matches: []MatchedEvidence{ev}}
			continue
		}

		// Positive match wins over non-matching sibling facts for multi-valued keys (e.g., features).
		if state == MatchMatched {
			prev.state = MatchMatched
			if confidence > prev.score {
				prev.score = confidence
			}
		}
		prev.matches = append(prev.matches, ev)
		res[docID] = prev
	}
	if err := rows.Err(); err != nil {
		return evalSet{}, err
	}
	return evalSet{docs: res, defaultState: MatchUnknown}, nil
}

func matchFactValue(op string, target any, valText *string, valNum *float64, valBool *bool) bool {
	if target == nil {
		return true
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

func (s *Service) evalGeoNear(ctx context.Context, g *GeoNearPredicate, scope searchScope) (evalSet, error) {
	if g.RadiusMeters <= 0 {
		return evalSet{}, fmt.Errorf("%w: geo_near.radius_meters must be positive", ErrInvalidInput)
	}

	var (
		query string
		args  []any
	)
	if scope.asOf != nil {
		query = `
			SELECT df.id, df.document_id, df.fact_key,
			       ST_Distance(df.value_geo, ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography)::float8 AS dist_m,
			       ST_DWithin(df.value_geo, ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography, $3) AS within_radius
			FROM document_facts df
			JOIN documents d ON d.id = df.document_id
			WHERE df.value_geo IS NOT NULL
			  AND ($4 = '' OR df.fact_key = $4)
			  AND ($5 = '' OR d.source = $5)
			  AND df.valid_from <= $6
			  AND (df.valid_to IS NULL OR df.valid_to > $6)
		`
		args = []any{g.Lon, g.Lat, g.RadiusMeters, g.FactKey, scope.source, *scope.asOf}
	} else {
		query = `
			SELECT df.id, df.document_id, df.fact_key,
			       ST_Distance(df.value_geo, ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography)::float8 AS dist_m,
			       ST_DWithin(df.value_geo, ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography, $3) AS within_radius
			FROM document_facts df
			JOIN documents d ON d.id = df.document_id
			WHERE d.deleted_at IS NULL
			  AND df.valid_to IS NULL
			  AND df.value_geo IS NOT NULL
			  AND ($4 = '' OR df.fact_key = $4)
			  AND ($5 = '' OR d.source = $5)
		`
		args = []any{g.Lon, g.Lat, g.RadiusMeters, g.FactKey, scope.source}
	}

	rows, err := s.pool.Query(ctx, query, args...)
	if err != nil {
		return evalSet{}, fmt.Errorf("geo_near query: %w", err)
	}
	defer rows.Close()

	res := make(map[string]evalOutcome)
	for rows.Next() {
		var (
			id           int64
			docID        string
			factKey      string
			distM        float64
			withinRadius bool
		)
		if err := rows.Scan(&id, &docID, &factKey, &distM, &withinRadius); err != nil {
			return evalSet{}, err
		}
		d := distM
		state := MatchNotMatched
		score := 0.0
		if withinRadius {
			state = MatchMatched
			score = 1.0 / (1.0 + distM/g.RadiusMeters)
		}
		ev := MatchedEvidence{
			FactID:    id,
			FactKey:   factKey,
			State:     state,
			DistanceM: &d,
		}
		prev, exists := res[docID]
		if !exists || (state == MatchMatched && (prev.state != MatchMatched || score > prev.score)) {
			res[docID] = evalOutcome{state: state, score: score, matches: append(prev.matches, ev)}
		}
	}
	if err := rows.Err(); err != nil {
		return evalSet{}, err
	}
	return evalSet{docs: res, defaultState: MatchUnknown}, nil
}

func (s *Service) evalVector(ctx context.Context, v *VectorPredicate, scope searchScope) (evalSet, error) {
	if strings.TrimSpace(v.Model) == "" || len(v.Vector) == 0 {
		return evalSet{}, fmt.Errorf("%w: vector.model and vector.vector are required", ErrInvalidInput)
	}
	kind := v.TargetKind
	if kind == "" {
		kind = "fact"
	}
	topK := int32(v.TopK)
	if topK <= 0 || topK > 1000 {
		topK = 200
	}
	vecStr := FormatVector(v.Vector)
	dims := int32(len(v.Vector))

	res := make(map[string]evalOutcome)
	if kind == "fact" {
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

		if len(scope.candidateDocIDs) > 0 {
			// Exact cosine similarity check over the narrowed candidate set (no ANN top_k truncation).
			rows, err := s.queries.SearchFactEmbeddingsForDocuments(ctx, db.SearchFactEmbeddingsForDocumentsParams{
				QueryVector:   vecStr,
				Model:         v.Model,
				Dims:          dims,
				DocumentIds:   scope.candidateDocIDs,
				Source:        scope.source,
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
			rows, err := s.queries.SearchFactEmbeddings768(ctx, db.SearchFactEmbeddings768Params{
				QueryVector:   vecStr,
				Model:         v.Model,
				Source:        scope.source,
				MinSimilarity: v.MinSimilarity,
				RowLimit:      topK,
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
			rows, err := s.queries.SearchFactEmbeddings(ctx, db.SearchFactEmbeddingsParams{
				QueryVector:   vecStr,
				Model:         v.Model,
				Dims:          dims,
				Source:        scope.source,
				MinSimilarity: v.MinSimilarity,
				RowLimit:      topK,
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
			ev := MatchedEvidence{
				FactKey:    r.factKey,
				Polarity:   Polarity(r.polarity),
				State:      state,
				Similarity: &sim,
				ValueText:  r.valueText,
			}
			if r.hasFactID {
				ev.FactID = r.documentFactID
			}
			prev, exists := res[r.documentID]
			if !exists {
				score := 0.0
				if state == MatchMatched {
					score = sim
				}
				res[r.documentID] = evalOutcome{state: state, score: score, matches: []MatchedEvidence{ev}}
			} else {
				if state == MatchMatched && (prev.state != MatchMatched || sim > prev.score) {
					prev.state = MatchMatched
					prev.score = sim
				}
				prev.matches = append(prev.matches, ev)
				res[r.documentID] = prev
			}
		}
		return evalSet{docs: res, defaultState: MatchUnknown}, nil
	}

	if len(scope.candidateDocIDs) > 0 {
		rows, err := s.queries.SearchContentEmbeddingsForDocuments(ctx, db.SearchContentEmbeddingsForDocumentsParams{
			QueryVector:   vecStr,
			TargetKind:    kind,
			Model:         v.Model,
			Dims:          dims,
			DocumentIds:   scope.candidateDocIDs,
			Source:        scope.source,
			MinSimilarity: v.MinSimilarity,
		})
		if err != nil {
			return evalSet{}, fmt.Errorf("search content embeddings (exact candidates): %w", err)
		}
		for _, r := range rows {
			sim := r.Similarity
			res[r.DocumentID] = evalOutcome{
				state: MatchMatched,
				score: sim,
				matches: []MatchedEvidence{{
					FactKey:    kind,
					State:      MatchMatched,
					Similarity: &sim,
				}},
			}
		}
		return evalSet{docs: res, defaultState: MatchUnknown}, nil
	}

	rows, err := s.queries.SearchContentEmbeddings(ctx, db.SearchContentEmbeddingsParams{
		QueryVector:   vecStr,
		TargetKind:    kind,
		Model:         v.Model,
		Dims:          dims,
		Source:        scope.source,
		MinSimilarity: v.MinSimilarity,
		RowLimit:      topK,
	})
	if err != nil {
		return evalSet{}, fmt.Errorf("search content embeddings: %w", err)
	}
	for _, r := range rows {
		sim := r.Similarity
		res[r.DocumentID] = evalOutcome{
			state: MatchMatched,
			score: sim,
			matches: []MatchedEvidence{{
				FactKey:    kind,
				State:      MatchMatched,
				Similarity: &sim,
			}},
		}
	}
	return evalSet{docs: res, defaultState: MatchUnknown}, nil
}

func (s *Service) evalContentHash(ctx context.Context, hash string, scope searchScope) (evalSet, error) {
	rows, err := s.queries.FindDocumentsByContentHash(ctx, hash)
	if err != nil {
		return evalSet{}, fmt.Errorf("find documents by content hash: %w", err)
	}
	res := make(map[string]evalOutcome, len(rows))
	for _, r := range rows {
		if scope.source != "" && r.Source != scope.source {
			continue
		}
		res[r.DocumentID] = evalOutcome{
			state: MatchMatched,
			score: 1.0,
			matches: []MatchedEvidence{{
				FactKey:   "content_hash",
				ValueText: hash,
				State:     MatchMatched,
			}},
		}
	}
	return evalSet{docs: res, defaultState: MatchUnknown}, nil
}
