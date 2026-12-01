package knowledge

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"knowledge/backend/internal/db"
)

type evalOutcome struct {
	state   MatchState
	score   float64
	matches []MatchedEvidence
}

// Search evaluates a nested 3-valued boolean query combining exact typed filters,
// spatial proximity (PostGIS), vector similarity (pgvector), content hashes,
// and temporal as_of snapshots.
func (s *Service) Search(ctx context.Context, q SearchQuery) (*SearchResult, error) {
	if q.Limit <= 0 || q.Limit > 500 {
		q.Limit = 50
	}
	if q.Offset < 0 {
		q.Offset = 0
	}

	if q.Condition == nil {
		return s.listAllActiveDocuments(ctx, q)
	}

	docMap, err := s.evalCondition(ctx, q.Condition, q.AsOf)
	if err != nil {
		return nil, err
	}

	hits := make([]SearchHit, 0, len(docMap))
	for docID, out := range docMap {
		if out.state == MatchMatched || (q.IncludeUnknown && out.state == MatchUnknown) {
			hits = append(hits, SearchHit{
				DocumentID: docID,
				State:      out.state,
				Score:      out.score,
				Matches:    out.matches,
			})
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
		return &SearchResult{Total: total, Hits: []SearchHit{}}, nil
	}
	end := min(q.Offset+q.Limit, total)
	return &SearchResult{
		Total: total,
		Hits:  hits[q.Offset:end],
	}, nil
}

func (s *Service) listAllActiveDocuments(ctx context.Context, q SearchQuery) (*SearchResult, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT id
		FROM documents
		WHERE deleted_at IS NULL
		ORDER BY id
		LIMIT $1 OFFSET $2
	`, q.Limit, q.Offset)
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
	if err := s.pool.QueryRow(ctx, `SELECT COUNT(*) FROM documents WHERE deleted_at IS NULL`).Scan(&total); err != nil {
		return nil, err
	}
	return &SearchResult{Total: total, Hits: hits}, nil
}

func (s *Service) evalCondition(ctx context.Context, c *Condition, asOf *time.Time) (map[string]evalOutcome, error) {
	switch {
	case len(c.And) > 0:
		return s.evalAnd(ctx, c.And, asOf)
	case len(c.Or) > 0:
		return s.evalOr(ctx, c.Or, asOf)
	case c.Not != nil:
		return s.evalNot(ctx, c.Not, asOf)
	case c.GeoNear != nil:
		return s.evalGeoNear(ctx, c.GeoNear, asOf)
	case c.Vector != nil:
		return s.evalVector(ctx, c.Vector)
	case c.ContentHash != "":
		return s.evalContentHash(ctx, c.ContentHash)
	case c.FactKey != "":
		return s.evalFactPredicate(ctx, c, asOf)
	default:
		return nil, fmt.Errorf("%w: empty search condition", ErrInvalidInput)
	}
}

func (s *Service) evalAnd(ctx context.Context, children []*Condition, asOf *time.Time) (map[string]evalOutcome, error) {
	childMaps := make([]map[string]evalOutcome, len(children))
	docIDs := make(map[string]struct{})
	for i, ch := range children {
		m, err := s.evalCondition(ctx, ch, asOf)
		if err != nil {
			return nil, err
		}
		childMaps[i] = m
		for id := range m {
			docIDs[id] = struct{}{}
		}
	}

	res := make(map[string]evalOutcome, len(docIDs))
	for docID := range docIDs {
		combined := MatchMatched
		var scoreSum float64
		var scoreCount int
		var matches []MatchedEvidence

		for _, m := range childMaps {
			out, ok := m[docID]
			if !ok {
				out = evalOutcome{state: MatchUnknown}
			}
			combined = kleeneAnd(combined, out.state)
			if out.state == MatchMatched {
				scoreSum += out.score
				scoreCount++
			}
			matches = append(matches, out.matches...)
		}
		score := 0.0
		if scoreCount > 0 {
			score = scoreSum / float64(scoreCount)
		}
		res[docID] = evalOutcome{state: combined, score: score, matches: matches}
	}
	return res, nil
}

func (s *Service) evalOr(ctx context.Context, children []*Condition, asOf *time.Time) (map[string]evalOutcome, error) {
	childMaps := make([]map[string]evalOutcome, len(children))
	docIDs := make(map[string]struct{})
	for i, ch := range children {
		m, err := s.evalCondition(ctx, ch, asOf)
		if err != nil {
			return nil, err
		}
		childMaps[i] = m
		for id := range m {
			docIDs[id] = struct{}{}
		}
	}

	res := make(map[string]evalOutcome, len(docIDs))
	for docID := range docIDs {
		combined := MatchNotMatched
		maxScore := 0.0
		var matches []MatchedEvidence

		for _, m := range childMaps {
			out, ok := m[docID]
			if !ok {
				out = evalOutcome{state: MatchUnknown}
			}
			combined = kleeneOr(combined, out.state)
			if out.state == MatchMatched && out.score > maxScore {
				maxScore = out.score
			}
			matches = append(matches, out.matches...)
		}
		res[docID] = evalOutcome{state: combined, score: maxScore, matches: matches}
	}
	return res, nil
}

func (s *Service) evalNot(ctx context.Context, child *Condition, asOf *time.Time) (map[string]evalOutcome, error) {
	m, err := s.evalCondition(ctx, child, asOf)
	if err != nil {
		return nil, err
	}
	res := make(map[string]evalOutcome, len(m))
	for docID, out := range m {
		neg := kleeneNot(out.state)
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
	return res, nil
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

func (s *Service) evalFactPredicate(ctx context.Context, c *Condition, asOf *time.Time) (map[string]evalOutcome, error) {
	op := strings.ToLower(strings.TrimSpace(c.Op))
	if op == "" {
		op = "eq"
	}

	var (
		query string
		args  []any
	)
	if asOf != nil {
		query = `
			SELECT df.id, df.document_id, df.fact_key, df.fact_type, df.polarity,
			       df.value_text, df.value_num, df.value_bool, df.value_unit, df.confidence
			FROM document_facts df
			JOIN documents d ON d.id = df.document_id
			WHERE df.fact_key = $1
			  AND df.valid_from <= $2
			  AND (df.valid_to IS NULL OR df.valid_to > $2)
		`
		args = []any{c.FactKey, *asOf}
	} else {
		query = `
			SELECT df.id, df.document_id, df.fact_key, df.fact_type, df.polarity,
			       df.value_text, df.value_num, df.value_bool, df.value_unit, df.confidence
			FROM document_facts df
			JOIN documents d ON d.id = df.document_id
			WHERE d.deleted_at IS NULL
			  AND df.valid_to IS NULL
			  AND df.fact_key = $1
		`
		args = []any{c.FactKey}
	}

	rows, err := s.pool.Query(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("query facts for %s: %w", c.FactKey, err)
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
			return nil, err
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
		return nil, err
	}
	return res, nil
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

func (s *Service) evalGeoNear(ctx context.Context, g *GeoNearPredicate, asOf *time.Time) (map[string]evalOutcome, error) {
	if g.RadiusMeters <= 0 {
		return nil, fmt.Errorf("%w: geo_near.radius_meters must be positive", ErrInvalidInput)
	}

	var (
		query string
		args  []any
	)
	if asOf != nil {
		query = `
			SELECT df.id, df.document_id, df.fact_key,
			       ST_Distance(df.value_geo, ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography)::float8 AS dist_m,
			       ST_DWithin(df.value_geo, ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography, $3) AS within_radius
			FROM document_facts df
			WHERE df.value_geo IS NOT NULL
			  AND ($4 = '' OR df.fact_key = $4)
			  AND df.valid_from <= $5
			  AND (df.valid_to IS NULL OR df.valid_to > $5)
		`
		args = []any{g.Lon, g.Lat, g.RadiusMeters, g.FactKey, *asOf}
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
		`
		args = []any{g.Lon, g.Lat, g.RadiusMeters, g.FactKey}
	}

	rows, err := s.pool.Query(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("geo_near query: %w", err)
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
			return nil, err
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
		return nil, err
	}
	return res, nil
}

func (s *Service) evalVector(ctx context.Context, v *VectorPredicate) (map[string]evalOutcome, error) {
	if strings.TrimSpace(v.Model) == "" || len(v.Vector) == 0 {
		return nil, fmt.Errorf("%w: vector.model and vector.vector are required", ErrInvalidInput)
	}
	kind := v.TargetKind
	if kind == "" {
		kind = "fact"
	}
	topK := int32(v.TopK)
	if topK <= 0 || topK > 500 {
		topK = 100
	}
	vecStr := FormatVector(v.Vector)
	dims := int32(len(v.Vector))

	res := make(map[string]evalOutcome)
	if kind == "fact" {
		rows, err := s.queries.SearchFactEmbeddings(ctx, db.SearchFactEmbeddingsParams{
			Column1: vecStr,
			Model:   v.Model,
			Dims:    dims,
			Column4: v.MinSimilarity,
			Limit:   topK,
		})
		if err != nil {
			return nil, fmt.Errorf("search fact embeddings: %w", err)
		}
		for _, r := range rows {
			if !r.DocumentID.Valid {
				continue
			}
			docID := r.DocumentID.String
			sim := r.Similarity
			state := MatchMatched
			if Polarity(r.Polarity) == PolarityNegative {
				state = MatchNotMatched
			}
			ev := MatchedEvidence{
				FactKey:    r.FactKey,
				Polarity:   Polarity(r.Polarity),
				State:      state,
				Similarity: &sim,
			}
			if r.DocumentFactID.Valid {
				ev.FactID = r.DocumentFactID.Int64
			}
			if r.ValueText.Valid {
				ev.ValueText = r.ValueText.String
			}
			prev, exists := res[docID]
			if !exists {
				score := 0.0
				if state == MatchMatched {
					score = sim
				}
				res[docID] = evalOutcome{state: state, score: score, matches: []MatchedEvidence{ev}}
			} else {
				if state == MatchMatched && (prev.state != MatchMatched || sim > prev.score) {
					prev.state = MatchMatched
					prev.score = sim
				}
				prev.matches = append(prev.matches, ev)
				res[docID] = prev
			}
		}
		return res, nil
	}

	rows, err := s.queries.SearchContentEmbeddings(ctx, db.SearchContentEmbeddingsParams{
		Column1:    vecStr,
		TargetKind: kind,
		Model:      v.Model,
		Dims:       dims,
		Column5:    v.MinSimilarity,
		Limit:      topK,
	})
	if err != nil {
		return nil, fmt.Errorf("search content embeddings: %w", err)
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
	return res, nil
}

func (s *Service) evalContentHash(ctx context.Context, hash string) (map[string]evalOutcome, error) {
	rows, err := s.queries.FindDocumentsByContentHash(ctx, hash)
	if err != nil {
		return nil, fmt.Errorf("find documents by content hash: %w", err)
	}
	res := make(map[string]evalOutcome, len(rows))
	for _, r := range rows {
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
	return res, nil
}
