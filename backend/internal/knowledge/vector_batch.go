package knowledge

import (
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
)

const (
	vecTextCacheCap          = 2048
	vecTextCacheMaxItems     = 250000
	vecTextCacheMaxEntry     = 80000
	vecTextCacheTTL          = 5 * time.Minute
	vecBatchScanLimit        = 16
	parallelWorkersPerGather = 5
)

type textHashSim struct {
	cacheID    int64
	hashKey    postingHashKey
	textHash   string
	similarity float64
}

type cachedVecTexts struct {
	key       string
	items     []textHashSim
	createdAt time.Time
}

type vecTextLRUCache struct {
	mu            sync.Mutex
	maxEntries    int
	maxTotalItems int
	maxEntryItems int
	ttl           time.Duration
	totalItems    int
	ll            *list.List
	m             map[string]*list.Element
}

func newVecTextLRUCache(maxEntries, maxTotalItems, maxEntryItems int, ttl time.Duration) *vecTextLRUCache {
	if maxEntries <= 0 {
		maxEntries = 256
	}
	if maxTotalItems <= 0 {
		maxTotalItems = 100000
	}
	if maxEntryItems <= 0 || maxEntryItems > maxTotalItems {
		maxEntryItems = maxTotalItems
	}
	return &vecTextLRUCache{
		maxEntries:    maxEntries,
		maxTotalItems: maxTotalItems,
		maxEntryItems: maxEntryItems,
		ttl:           ttl,
		ll:            list.New(),
		m:             make(map[string]*list.Element),
	}
}

func (c *vecTextLRUCache) Get(key string) ([]textHashSim, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	el, ok := c.m[key]
	if !ok {
		return nil, false
	}
	entry := el.Value.(cachedVecTexts)
	if c.ttl > 0 && time.Since(entry.createdAt) >= c.ttl {
		c.removeElementLocked(el)
		return nil, false
	}
	c.ll.MoveToFront(el)
	return entry.items, true
}

func (c *vecTextLRUCache) Put(key string, items []textHashSim) {
	if len(items) > c.maxEntryItems {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.m[key]; ok {
		prev := el.Value.(cachedVecTexts)
		c.totalItems -= len(prev.items)
		el.Value = cachedVecTexts{key: key, items: items, createdAt: time.Now()}
		c.totalItems += len(items)
		c.ll.MoveToFront(el)
		c.evictLocked()
		return
	}
	el := c.ll.PushFront(cachedVecTexts{key: key, items: items, createdAt: time.Now()})
	c.m[key] = el
	c.totalItems += len(items)
	c.evictLocked()
}

func (c *vecTextLRUCache) Reset() {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.ll.Init()
	clear(c.m)
	c.totalItems = 0
	c.mu.Unlock()
}

func (c *vecTextLRUCache) evictLocked() {
	for c.ll.Len() > c.maxEntries || c.totalItems > c.maxTotalItems {
		last := c.ll.Back()
		if last == nil {
			break
		}
		c.removeElementLocked(last)
	}
}

func (c *vecTextLRUCache) removeElementLocked(el *list.Element) {
	entry := el.Value.(cachedVecTexts)
	c.ll.Remove(el)
	delete(c.m, entry.key)
	c.totalItems -= len(entry.items)
}

func vecTextCacheKey(model string, dims int32, minSim float64, vec []float32) string {
	h := sha256.New()
	h.Write([]byte(model))
	h.Write([]byte{0})
	var dbuf [4]byte
	binary.LittleEndian.PutUint32(dbuf[:], uint32(dims))
	h.Write(dbuf[:])
	var sbuf [8]byte
	binary.LittleEndian.PutUint64(sbuf[:], math.Float64bits(minSim))
	h.Write(sbuf[:])
	var fbuf [4]byte
	for _, f := range vec {
		binary.LittleEndian.PutUint32(fbuf[:], math.Float32bits(f))
		h.Write(fbuf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func vecEvalKey(v *VectorPredicate) string {
	base := vecTextCacheKey(v.Model, int32(len(v.Vector)), v.MinSimilarity, v.Vector)
	prefix := strings.TrimSpace(v.FactKeyPrefix)
	keys := normalizeSelectorList(v.FactKeys)
	if prefix == "" && len(keys) == 0 {
		return base
	}
	sort.Strings(keys)
	return base + "|" + prefix + "|" + strings.Join(keys, ",")
}

type vecLookupRequest struct {
	key    string
	model  string
	dims   int32
	minSim float64
	vec    []float32
}

func collectVectorPredicates(c *Condition, seen map[string]struct{}, out *[]vecLookupRequest) {
	if c == nil {
		return
	}
	if c.Vector != nil && len(c.Vector.Vector) > 0 && strings.TrimSpace(c.Vector.Model) != "" {
		kind := strings.TrimSpace(c.Vector.TargetKind)
		if kind == "" || kind == "fact" {
			dims := int32(len(c.Vector.Vector))
			key := vecTextCacheKey(c.Vector.Model, dims, c.Vector.MinSimilarity, c.Vector.Vector)
			if _, dup := seen[key]; !dup {
				seen[key] = struct{}{}
				*out = append(*out, vecLookupRequest{
					key:    key,
					model:  c.Vector.Model,
					dims:   dims,
					minSim: c.Vector.MinSimilarity,
					vec:    c.Vector.Vector,
				})
			}
		}
		return
	}
	if c.Not != nil {
		collectVectorPredicates(c.Not, seen, out)
	}
	for _, ch := range c.And {
		collectVectorPredicates(ch, seen, out)
	}
	for _, ch := range c.Or {
		collectVectorPredicates(ch, seen, out)
	}
}

func collectVectorPredicateNodes(c *Condition, seen map[string]struct{}, out *[]*VectorPredicate) {
	if c == nil {
		return
	}
	if c.Vector != nil && len(c.Vector.Vector) > 0 && strings.TrimSpace(c.Vector.Model) != "" {
		kind := strings.TrimSpace(c.Vector.TargetKind)
		if kind == "" || kind == "fact" {
			k := vecEvalKey(c.Vector)
			if _, dup := seen[k]; !dup {
				seen[k] = struct{}{}
				*out = append(*out, c.Vector)
			}
		}
		return
	}
	if c.Not != nil {
		collectVectorPredicateNodes(c.Not, seen, out)
	}
	for _, ch := range c.And {
		collectVectorPredicateNodes(ch, seen, out)
	}
	for _, ch := range c.Or {
		collectVectorPredicateNodes(ch, seen, out)
	}
}

func normalizeL2(vec []float32) []float32 {
	var sum float64
	for _, x := range vec {
		f := float64(x)
		sum += f * f
	}
	if sum <= 0 || math.Abs(sum-1.0) <= 1e-6 {
		return vec
	}
	inv := float32(1.0 / math.Sqrt(sum))
	out := make([]float32, len(vec))
	for i, x := range vec {
		out[i] = x * inv
	}
	return out
}

// prefetchMatchedFactTexts resolves all uncached vector predicates across a
// condition subtree in a single parallel scan of fact_embedding_cache per
// (model, dims) group, storing exact threshold matches (no top-K cap) into
// both the service LRU cache and the request-scoped map.
func (s *Service) prefetchMatchedFactTexts(ctx context.Context, conds []*Condition, scope *searchScope) error {
	seen := make(map[string]struct{})
	var reqs []vecLookupRequest
	for _, c := range conds {
		collectVectorPredicates(c, seen, &reqs)
	}
	if len(reqs) == 0 {
		return nil
	}

	type groupKey struct {
		model string
		dims  int32
	}
	byGroup := make(map[groupKey][]vecLookupRequest)
	var groups []groupKey
	for _, req := range reqs {
		if scope.prefetchedVecs != nil {
			if _, ok := scope.prefetchedVecs[req.key]; ok {
				continue
			}
		}
		if s.vecTextCache != nil {
			if cached, ok := s.vecTextCache.Get(req.key); ok {
				if scope.prefetchedVecs == nil {
					scope.prefetchedVecs = make(map[string][]textHashSim, len(reqs))
				}
				scope.prefetchedVecs[req.key] = cached
				continue
			}
		}
		gk := groupKey{model: req.model, dims: req.dims}
		if _, exists := byGroup[gk]; !exists {
			groups = append(groups, gk)
		}
		byGroup[gk] = append(byGroup[gk], req)
	}
	if len(groups) == 0 {
		return nil
	}

	// Copy-on-write scope.prefetchedVecs so sibling goroutines never race.
	merged := make(map[string][]textHashSim, len(scope.prefetchedVecs)+len(reqs))
	for k, v := range scope.prefetchedVecs {
		merged[k] = v
	}

	var vecSnap *vectorIndexSnapshot
	if s.vecIdx != nil {
		if snap, err := s.vecIdx.TrySync(ctx); err == nil && snap != nil {
			vecSnap = snap
		}
	}

	for _, gk := range groups {
		batch := byGroup[gk]
		if vecSnap != nil {
			certain, boundaryIDs := vecSnap.SearchBatch(gk.model, gk.dims, batch)
			results, err := s.rescoreBoundaryExact(ctx, gk.dims, batch, certain, boundaryIDs)
			if err != nil {
				return err
			}
			for i, req := range batch {
				items := results[i]
				if items == nil {
					items = []textHashSim{}
				}
				merged[req.key] = items
				if s.vecTextCache != nil {
					s.vecTextCache.Put(req.key, items)
				}
			}
			continue
		}
		for start := 0; start < len(batch); start += vecBatchScanLimit {
			end := min(start+vecBatchScanLimit, len(batch))
			chunk := batch[start:end]
			results, err := s.scanFactEmbeddingCacheExactBatch(ctx, gk.model, gk.dims, chunk)
			if err != nil {
				return err
			}
			for i, req := range chunk {
				items := results[i]
				if items == nil {
					items = []textHashSim{}
				}
				merged[req.key] = items
				if s.vecTextCache != nil {
					s.vecTextCache.Put(req.key, items)
				}
			}
		}
	}
	scope.prefetchedVecs = merged
	return nil
}

// scanFactEmbeddingCacheExactBatch performs an exact parallel scan of
// fact_embedding_cache for one or more query vectors sharing (model, dims).
// Uses cosine distance (<=>) to remain exact even for unnormalized stored vectors.
func (s *Service) scanFactEmbeddingCacheExactBatch(ctx context.Context, model string, dims int32, reqs []vecLookupRequest) ([][]textHashSim, error) {
	if len(reqs) == 0 {
		return nil, nil
	}

	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{AccessMode: pgx.ReadOnly})
	if err != nil {
		return nil, fmt.Errorf("begin exact fact text lookup tx: %w", err)
	}
	defer tx.Rollback(ctx)

	if _, err := tx.Exec(ctx, fmt.Sprintf("SET LOCAL max_parallel_workers_per_gather = %d; SET LOCAL jit = off; SET LOCAL parallel_setup_cost = 0; SET LOCAL parallel_tuple_cost = 0;", parallelWorkersPerGather)); err != nil {
		return nil, fmt.Errorf("configure parallel exact scan: %w", err)
	}

	castExpr := "halfvec"
	if dims == 768 {
		castExpr = "halfvec(768)"
	}

	if len(reqs) == 1 {
		req := reqs[0]
		vecStr := FormatVector(req.vec)
		rows, err := tx.Query(ctx, fmt.Sprintf(`
			SELECT c.id,
			       c.text_hash,
			       (1.0 - (c.embedding::%s <=> $1::%s))::float8 AS similarity
			FROM fact_embedding_cache c
			WHERE c.dims = $2
			  AND c.model = $3
			  AND (c.embedding::%s <=> $1::%s) <= (1.0 - $4::float8)
		`, castExpr, castExpr, castExpr, castExpr), vecStr, dims, model, req.minSim)
		if err != nil {
			return nil, fmt.Errorf("exact fact_embedding_cache lookup: %w", err)
		}
		matched := make([]textHashSim, 0, 256)
		for rows.Next() {
			var (
				cid int64
				th  string
				sim float64
			)
			if err := rows.Scan(&cid, &th, &sim); err != nil {
				rows.Close()
				return nil, err
			}
			matched = append(matched, textHashSim{cacheID: cid, textHash: th, similarity: sim})
		}
		rowsErr := rows.Err()
		rows.Close()
		if rowsErr != nil {
			return nil, rowsErr
		}
		return [][]textHashSim{matched}, nil
	}

	args := make([]any, 0, 2+len(reqs)*2)
	args = append(args, model, dims)
	var valuesSQL strings.Builder
	for i, req := range reqs {
		if i > 0 {
			valuesSQL.WriteString(",\n\t\t\t\t")
		}
		vecParam := len(args) + 1
		distParam := len(args) + 2
		args = append(args, FormatVector(req.vec), 1.0-req.minSim)
		fmt.Fprintf(&valuesSQL, "(%d, c.embedding::%s <=> $%d::%s, $%d::float8)", i, castExpr, vecParam, castExpr, distParam)
	}

	query := `
		SELECT c.id,
		       c.text_hash,
		       s.idx,
		       (1.0 - s.dist)::float8 AS similarity
		FROM fact_embedding_cache c
		CROSS JOIN LATERAL (
			VALUES
				` + valuesSQL.String() + `
		) AS s(idx, dist, max_dist)
		WHERE c.dims = $2
		  AND c.model = $1
		  AND s.dist <= s.max_dist`

	rows, err := tx.Query(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("exact batch fact_embedding_cache lookup: %w", err)
	}
	out := make([][]textHashSim, len(reqs))
	for rows.Next() {
		var (
			cid int64
			th  string
			idx int
			sim float64
		)
		if err := rows.Scan(&cid, &th, &idx, &sim); err != nil {
			rows.Close()
			return nil, err
		}
		if idx >= 0 && idx < len(out) {
			out[idx] = append(out[idx], textHashSim{cacheID: cid, textHash: th, similarity: sim})
		}
	}
	rowsErr := rows.Err()
	rows.Close()
	if rowsErr != nil {
		return nil, rowsErr
	}
	return out, nil
}

// prefetchSmallCandidateVectors evaluates multiple vector predicates over a small
// candidate set (<= smallCandidateCutoff) in ONE SQL query per (model, dims) group,
// joining embeddings -> fact_embedding_cache via compact cache_id.
func (s *Service) prefetchSmallCandidateVectors(ctx context.Context, conds []*Condition, scope *searchScope) error {
	if scope.asOf != nil || len(scope.candidateDocIDs) == 0 || len(scope.candidateDocIDs) > smallCandidateCutoff {
		return nil
	}
	seen := make(map[string]struct{})
	var preds []*VectorPredicate
	for _, c := range conds {
		collectVectorPredicateNodes(c, seen, &preds)
	}
	if len(preds) == 0 {
		return nil
	}

	type predItem struct {
		evalKey       string
		pred          *VectorPredicate
		factKeySet    map[string]struct{}
		factKeyPrefix string
	}
	type groupKey struct {
		model string
		dims  int32
	}
	byGroup := make(map[groupKey][]predItem)
	var groupOrder []groupKey
	for _, v := range preds {
		ek := vecEvalKey(v)
		if scope.prefetchedVecEval != nil {
			if _, done := scope.prefetchedVecEval[ek]; done {
				continue
			}
		}
		fks := normalizeSelectorList(v.FactKeys)
		var fkSet map[string]struct{}
		if len(fks) > 0 {
			fkSet = make(map[string]struct{}, len(fks))
			for _, k := range fks {
				fkSet[k] = struct{}{}
			}
		}
		gk := groupKey{model: v.Model, dims: int32(len(v.Vector))}
		if _, ok := byGroup[gk]; !ok {
			groupOrder = append(groupOrder, gk)
		}
		byGroup[gk] = append(byGroup[gk], predItem{
			evalKey:       ek,
			pred:          v,
			factKeySet:    fkSet,
			factKeyPrefix: strings.TrimSpace(v.FactKeyPrefix),
		})
	}
	if len(groupOrder) == 0 {
		return nil
	}

	merged := make(map[string]evalSet, len(scope.prefetchedVecEval)+len(preds))
	for k, v := range scope.prefetchedVecEval {
		merged[k] = v
	}

	for _, gk := range groupOrder {
		items := byGroup[gk]
		sharedPrefix := items[0].factKeyPrefix
		if len(items[0].factKeySet) > 0 {
			sharedPrefix = ""
		}
		for _, it := range items[1:] {
			if it.factKeyPrefix != sharedPrefix || len(it.factKeySet) > 0 {
				sharedPrefix = ""
				break
			}
		}
		castExpr := "halfvec"
		if gk.dims == 768 {
			castExpr = "halfvec(768)"
		}

		for start := 0; start < len(items); start += vecBatchScanLimit {
			chunk := items[start:min(start+vecBatchScanLimit, len(items))]
			args := make([]any, 0, 5+len(chunk)*2)
			args = append(args, scope.candidateDocIDs, gk.model, gk.dims, scope.sources, sharedPrefix)
			var valuesSQL strings.Builder
			for i, it := range chunk {
				if i > 0 {
					valuesSQL.WriteString(",\n\t\t\t\t")
				}
				vecParam := len(args) + 1
				distParam := len(args) + 2
				args = append(args, FormatVector(it.pred.Vector), 1.0-it.pred.MinSimilarity)
				fmt.Fprintf(&valuesSQL, "(%d, ce.emb <=> $%d::%s, $%d::float8)", i, vecParam, castExpr, distParam)
			}

			query := fmt.Sprintf(`
				WITH cand_embs AS MATERIALIZED (
					SELECT df.document_id, df.id AS document_fact_id, df.fact_key, df.polarity, df.value_text,
					       c.embedding::%s AS emb
					FROM document_facts df
					JOIN documents d
					  ON d.id = df.document_id
					 AND d.deleted_at IS NULL
					 AND ($4::text[] IS NULL OR d.source = ANY($4::text[]))
					JOIN embeddings e
					  ON e.document_fact_id = df.id
					 AND e.target_kind = 'fact'
					 AND e.model = $2
					 AND e.dims = $3
					 AND e.cache_id IS NOT NULL
					JOIN fact_embedding_cache c
					  ON c.id = e.cache_id
					WHERE df.document_id = ANY($1::text[])
					  AND df.valid_to IS NULL
					  AND ($5::text = '' OR df.fact_key LIKE $5::text || '%%')
				)
				SELECT s.idx, ce.document_id, ce.document_fact_id, ce.fact_key, ce.polarity, ce.value_text,
				       (1.0 - s.dist)::float8 AS similarity
				FROM cand_embs ce
				CROSS JOIN LATERAL (
					VALUES
						%s
				) AS s(idx, dist, max_dist)
				WHERE s.dist <= s.max_dist`, castExpr, valuesSQL.String())

			rows, err := s.pool.Query(ctx, query, args...)
			if err != nil {
				return fmt.Errorf("vector batch small candidates: %w", err)
			}
			perItem := make([]map[string]evalOutcome, len(chunk))
			for i := range perItem {
				perItem[i] = make(map[string]evalOutcome)
			}
			for rows.Next() {
				var (
					idx      int
					docID    pgtype.Text
					factID   pgtype.Int8
					factKey  string
					polarity string
					valText  pgtype.Text
					sim      float64
				)
				if err := rows.Scan(&idx, &docID, &factID, &factKey, &polarity, &valText, &sim); err != nil {
					rows.Close()
					return err
				}
				if !docID.Valid || idx < 0 || idx >= len(chunk) {
					continue
				}
				it := chunk[idx]
				if len(it.factKeySet) > 0 {
					if _, ok := it.factKeySet[factKey]; !ok {
						continue
					}
				}
				if it.factKeyPrefix != "" && !strings.HasPrefix(factKey, it.factKeyPrefix) {
					continue
				}
				updateSmallCandidateOutcome(perItem[idx], docID.String, factID, factKey, polarity, valText.String, sim, scope.idsOnly)
			}
			rowsErr := rows.Err()
			rows.Close()
			if rowsErr != nil {
				return rowsErr
			}
			for i, it := range chunk {
				merged[it.evalKey] = evalSet{docs: perItem[i], defaultState: MatchUnknown}
			}
		}
	}
	scope.prefetchedVecEval = merged
	return nil
}

func updateSmallCandidateOutcome(
	res map[string]evalOutcome,
	docID string,
	factID pgtype.Int8,
	factKey, polarity, valText string,
	sim float64,
	idsOnly bool,
) {
	state := MatchMatched
	if Polarity(polarity) == PolarityNegative {
		state = MatchNotMatched
	}
	var ev MatchedEvidence
	if !idsOnly {
		sVal := sim
		ev = MatchedEvidence{
			FactKey:    factKey,
			Polarity:   Polarity(polarity),
			State:      state,
			Similarity: &sVal,
			ValueText:  valText,
		}
		if factID.Valid {
			ev.FactID = factID.Int64
		}
	}
	prev, exists := res[docID]
	if !exists {
		score, pos := 0.0, 0
		if state == MatchMatched {
			score, pos = sim, 1
		}
		var matches []MatchedEvidence
		if !idsOnly {
			matches = []MatchedEvidence{ev}
		}
		res[docID] = evalOutcome{state: state, score: score, positiveMatches: pos, matches: matches}
		return
	}
	if state == MatchMatched {
		if prev.state != MatchMatched || sim > prev.score ||
			(sim == prev.score && !idsOnly && len(prev.matches) > 0 && ev.FactID > 0 && (prev.matches[0].FactID == 0 || ev.FactID < prev.matches[0].FactID)) {
			prev.state = MatchMatched
			prev.score = sim
			prev.positiveMatches = 1
			if !idsOnly {
				prev.matches = []MatchedEvidence{ev}
			}
		}
	} else if !idsOnly && prev.state != MatchMatched {
		prevSim := -1.0
		prevFID := int64(0)
		if len(prev.matches) > 0 {
			if prev.matches[0].Similarity != nil {
				prevSim = *prev.matches[0].Similarity
			}
			prevFID = prev.matches[0].FactID
		}
		if sim > prevSim || (sim == prevSim && ev.FactID > 0 && (prevFID == 0 || ev.FactID < prevFID)) {
			prev.matches = []MatchedEvidence{ev}
		}
	}
	res[docID] = prev
}

// evalVectorFromPrefetched resolves a VectorPredicate using already-scanned
// (cacheID, similarity) pairs from fact_embedding_cache, avoiding a second
// vector table scan.
func (s *Service) evalVectorFromPrefetched(ctx context.Context, v *VectorPredicate, matched []textHashSim, scope searchScope) (evalSet, error) {
	if len(matched) == 0 {
		return evalSet{docs: map[string]evalOutcome{}, defaultState: MatchUnknown}, nil
	}

	// Fast in-memory CSR postings path when enabled and idsOnly.
	if scope.idsOnly && scope.asOf == nil && s.postingsIdx != nil {
		if snap, err := s.postingsIdx.Sync(ctx); err == nil && snap != nil {
			sets := snap.EvalGroupIDsOnly(v.Model, int32(len(v.Vector)), normalizeSelectorList(v.FactKeys), strings.TrimSpace(v.FactKeyPrefix), []vecEvalBatchItem{{matched: matched}}, scope)
			return sets[0], nil
		}
	}

	cacheIDs := make([]int64, len(matched))
	sims := make([]float64, len(matched))
	for i, m := range matched {
		cacheIDs[i] = m.cacheID
		sims[i] = m.similarity
	}

	factKeys := normalizeSelectorList(v.FactKeys)
	factKeyPrefix := strings.TrimSpace(v.FactKeyPrefix)

	var (
		query string
		args  []any
	)
	if len(scope.candidateDocIDs) > 0 {
		query = `
			WITH mt AS MATERIALIZED (
				SELECT u.cache_id, u.similarity
				FROM unnest($1::bigint[], $2::float8[]) AS u(cache_id, similarity)
			),
			cand AS MATERIALIZED (
				SELECT d.id AS document_id
				FROM unnest($3::text[]) AS u(document_id)
				JOIN documents d ON d.id = u.document_id
				WHERE d.deleted_at IS NULL
				  AND ($4::text[] IS NULL OR d.source = ANY($4::text[]))
			)
			SELECT DISTINCT ON (e.document_id, df.polarity)
			       e.document_id,
			       e.document_fact_id,
			       df.fact_key,
			       df.polarity,
			       df.value_text,
			       mt.similarity
			FROM mt
			JOIN embeddings e
			  ON e.target_kind = 'fact'
			 AND e.cache_id = mt.cache_id
			JOIN cand ON cand.document_id = e.document_id
			JOIN document_facts df
			  ON df.id = e.document_fact_id
			 AND df.valid_to IS NULL
			WHERE ($5::text[] IS NULL OR df.fact_key = ANY($5::text[]))
			  AND ($6::text = '' OR df.fact_key LIKE $6::text || '%')
			ORDER BY e.document_id, df.polarity, mt.similarity DESC, e.document_fact_id ASC`
		args = []any{cacheIDs, sims, scope.candidateDocIDs, scope.sources, factKeys, factKeyPrefix}
	} else {
		query = `
			WITH mt AS MATERIALIZED (
				SELECT u.cache_id, u.similarity
				FROM unnest($1::bigint[], $2::float8[]) AS u(cache_id, similarity)
			),
			best_per_doc AS MATERIALIZED (
				SELECT DISTINCT ON (e.document_id, df.polarity)
				       e.document_id,
				       e.document_fact_id,
				       df.fact_key,
				       df.polarity,
				       df.value_text,
				       mt.similarity
				FROM mt
				JOIN embeddings e
				  ON e.target_kind = 'fact'
				 AND e.cache_id = mt.cache_id
				JOIN document_facts df
				  ON df.id = e.document_fact_id
				 AND df.valid_to IS NULL
				WHERE ($3::text[] IS NULL OR df.fact_key = ANY($3::text[]))
				  AND ($4::text = '' OR df.fact_key LIKE $4::text || '%')
				ORDER BY e.document_id, df.polarity, mt.similarity DESC, e.document_fact_id ASC
			)
			SELECT b.document_id,
			       b.document_fact_id,
			       b.fact_key,
			       b.polarity,
			       b.value_text,
			       b.similarity
			FROM best_per_doc b
			JOIN documents d ON d.id = b.document_id
			WHERE d.deleted_at IS NULL
			  AND ($5::text[] IS NULL OR d.source = ANY($5::text[]))`
		args = []any{cacheIDs, sims, factKeys, factKeyPrefix, scope.sources}
	}

	rows, err := s.pool.Query(ctx, query, args...)
	if err != nil {
		return evalSet{}, fmt.Errorf("eval vector from prefetched cache_ids: %w", err)
	}
	defer rows.Close()

	res := make(map[string]evalOutcome)
	for rows.Next() {
		var (
			docID    pgtype.Text
			factID   pgtype.Int8
			factKey  string
			polarity string
			valText  pgtype.Text
			sim      float64
		)
		if err := rows.Scan(&docID, &factID, &factKey, &polarity, &valText, &sim); err != nil {
			return evalSet{}, err
		}
		if !docID.Valid {
			continue
		}
		updateSmallCandidateOutcome(res, docID.String, factID, factKey, polarity, valText.String, sim, scope.idsOnly)
	}
	if err := rows.Err(); err != nil {
		return evalSet{}, err
	}
	return evalSet{docs: res, defaultState: MatchUnknown}, nil
}

type vecEvalBatchItem struct {
	evalKey string
	matched []textHashSim
}
