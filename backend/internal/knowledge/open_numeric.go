package knowledge

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

// IndexedFactKey represents a distinct (fact_key, unit) pair observed in the
// knowledge index, with zero domain-specific schema or alias definitions.
type IndexedFactKey struct {
	FactKey  string // Raw key as stored in knowledge (e.g. "sea_distance", "price", "mileage")
	Unit     string // Stored unit (e.g. "m", "USD", "months", "")
	DocCount int    // Distinct documents containing this (FactKey, Unit), used for empty-query frequency prior
}

// OpenNumericQuery is a domain-agnostic numeric matcher sent from a lightweight
// query parser to knowledge without knowing internal fact_key names.
type OpenNumericQuery struct {
	Fact            string                        `json:"fact,omitempty"`
	FactVector      []float32                     `json:"fact_vector,omitempty"`
	Op              string                        `json:"op"`
	Value           float64                       `json:"value"`
	ValueMax        *float64                      `json:"value_max,omitempty"`
	Unit            string                        `json:"unit,omitempty"`
	UnitConversions map[string]map[string]float64 `json:"unit_conversions,omitempty"`
}

// OpenKeyMatch is one resolved indexed fact_key and its cosine similarity.
type OpenKeyMatch struct {
	FactKey    string
	StoredUnit string
	Scale      float64 // Multiply query value by Scale to express it in StoredUnit
	Similarity float64
}

// OpenResolveDecision captures diagnostics for an OpenNumericResolver call.
type OpenResolveDecision struct {
	Method        string // "frequency_prior" | "embedding" | "fallback"
	QueryText     string
	Matches       []OpenKeyMatch
	BestSim       float64
	RunnerUpSim   float64
	CandidateKeys int
}

// OpenResolverConfig tunes the domain-agnostic thresholds of OpenNumericResolver.
type OpenResolverConfig struct {
	MinKeySimilarity   float64 // Default: 0.72
	MinCountSimilarity float64 // Default: 0.75
	SelfCompetingDelta float64 // Default: 0.025
	DominantPriorShare float64 // Default: 0.50
}

func (c OpenResolverConfig) withDefaults() OpenResolverConfig {
	if c.MinKeySimilarity <= 0 {
		c.MinKeySimilarity = 0.72
	}
	if c.MinCountSimilarity <= 0 {
		c.MinCountSimilarity = 0.75
	}
	if c.SelfCompetingDelta <= 0 {
		c.SelfCompetingDelta = 0.025
	}
	if c.DominantPriorShare <= 0 {
		c.DominantPriorShare = 0.50
	}
	return c
}

type siUnit struct {
	dim   string
	canon string
	scale float64
}

func canonicalSIUnit(raw string) siUnit {
	u := strings.ToLower(strings.TrimSpace(raw))
	switch u {
	case "", "count":
		return siUnit{dim: "count", canon: "", scale: 1}
	case "m", "meter", "meters", "metre", "metres":
		return siUnit{dim: "length", canon: "m", scale: 1}
	case "cm", "centimeter", "centimeters":
		return siUnit{dim: "length", canon: "m", scale: 0.01}
	case "km", "kilometer", "kilometers", "kilometre", "kilometres":
		return siUnit{dim: "length", canon: "m", scale: 1000}
	case "m2", "m²", "sqm", "sq_m":
		return siUnit{dim: "area", canon: "m2", scale: 1}
	case "min", "minute", "minutes":
		return siUnit{dim: "time_short", canon: "min", scale: 1}
	case "h", "hr", "hour", "hours":
		return siUnit{dim: "time_short", canon: "min", scale: 60}
	case "month", "months":
		return siUnit{dim: "time_cal", canon: "months", scale: 1}
	case "year", "years", "yr":
		return siUnit{dim: "time_cal", canon: "months", scale: 12}
	case "week", "weeks":
		return siUnit{dim: "time_cal", canon: "months", scale: 1.0 / 4.345}
	case "day", "days":
		return siUnit{dim: "time_cal", canon: "months", scale: 1.0 / 30.0}
	case "usd", "vnd", "eur", "rub", "gbp", "jpy":
		return siUnit{dim: "currency", canon: strings.ToUpper(u), scale: 1}
	case "hp", "kw":
		if u == "kw" {
			return siUnit{dim: "power", canon: "hp", scale: 1.34102}
		}
		return siUnit{dim: "power", canon: "hp", scale: 1}
	default:
		return siUnit{dim: "custom:" + u, canon: u, scale: 1}
	}
}

func isSelfIdentifyingDim(dim string) bool {
	switch dim {
	case "currency", "area", "time_cal", "power":
		return true
	default:
		return false
	}
}

func openUnitConversionFactor(fromUnit, toUnit string, conversions map[string]map[string]float64) (float64, bool) {
	f := canonicalSIUnit(fromUnit)
	t := canonicalSIUnit(toUnit)
	if f.dim != t.dim {
		return 0, false
	}
	if f.dim == "currency" {
		if f.canon == t.canon {
			return 1, true
		}
		if conversions != nil {
			if m, ok := conversions[f.canon]; ok {
				if rate, ok := m[t.canon]; ok && rate > 0 {
					return rate, true
				}
			}
			if m, ok := conversions[t.canon]; ok {
				if rate, ok := m[f.canon]; ok && rate > 0 {
					return 1.0 / rate, true
				}
			}
		}
		return 0, false
	}
	if t.scale == 0 {
		return 0, false
	}
	return f.scale / t.scale, true
}

func humanizeFactKey(key string) string {
	s := strings.ReplaceAll(strings.TrimSpace(key), "_", " ")
	s = strings.ReplaceAll(s, "-", " ")
	return strings.Join(strings.Fields(s), " ")
}

type openKeyEntry struct {
	raw   IndexedFactKey
	unit  siUnit
	label string
	vec   []float32
}

type openCand struct {
	entry openKeyEntry
	scale float64
}

// OpenNumericResolver resolves free-form OpenNumericQuery predicates against an
// open set of indexed (fact_key, unit) pairs with zero domain hardcoding.
type OpenNumericResolver struct {
	cfg      OpenResolverConfig
	model    string
	dims     int32
	embedder FactEmbedder

	mu       sync.RWMutex
	vecCache map[string][]float32
}

// NewOpenNumericResolver creates a domain-agnostic open-schema numeric resolver.
func NewOpenNumericResolver(embedder FactEmbedder, model string, dims int32, cfg OpenResolverConfig) *OpenNumericResolver {
	if strings.TrimSpace(model) == "" {
		model = "embedding"
	}
	if dims <= 0 {
		dims = llmclient.DefaultEmbeddingDims
	}
	return &OpenNumericResolver{
		cfg:      cfg.withDefaults(),
		model:    model,
		dims:     dims,
		embedder: embedder,
		vecCache: make(map[string][]float32),
	}
}

func (r *OpenNumericResolver) embedTexts(ctx context.Context, texts []string) (map[string][]float32, error) {
	out := make(map[string][]float32, len(texts))
	var misses []string
	var missKeys []string
	seen := make(map[string]struct{}, len(texts))

	r.mu.RLock()
	for _, t := range texts {
		k := strings.ToLower(strings.Join(strings.Fields(strings.TrimSpace(t)), " "))
		if k == "" {
			continue
		}
		if _, dup := seen[k]; dup {
			continue
		}
		seen[k] = struct{}{}
		if v, ok := r.vecCache[k]; ok {
			out[k] = v
		} else {
			misses = append(misses, t)
			missKeys = append(missKeys, k)
		}
	}
	r.mu.RUnlock()

	if len(misses) == 0 {
		return out, nil
	}
	if r.embedder == nil {
		return out, nil
	}

	const maxBatch = 32
	embedded := make([][]float32, 0, len(misses))
	for start := 0; start < len(misses); start += maxBatch {
		end := start + maxBatch
		if end > len(misses) {
			end = len(misses)
		}
		vecs, err := r.embedder.CreateEmbeddings(ctx, llmclient.EmbeddingsRequest{
			Model:      r.model,
			Input:      misses[start:end],
			TaskType:   "RETRIEVAL_QUERY",
			Dimensions: int(r.dims),
		})
		if err != nil {
			return nil, err
		}
		embedded = append(embedded, vecs...)
	}
	if len(embedded) != len(misses) {
		return nil, fmt.Errorf("open numeric embedder returned %d vectors for %d texts", len(embedded), len(misses))
	}

	r.mu.Lock()
	// Bound cache size cleanly.
	if len(r.vecCache) > 8192 {
		r.vecCache = make(map[string][]float32, len(misses))
	}
	for i, v := range embedded {
		nv := normalizeOpenVec(v)
		r.vecCache[missKeys[i]] = nv
		out[missKeys[i]] = nv
	}
	r.mu.Unlock()
	return out, nil
}

// Resolve maps a free-form OpenNumericQuery to one or more indexed fact_keys
// (returned as an exact Condition or OR of Conditions), or nil for fallback.
func (r *OpenNumericResolver) Resolve(ctx context.Context, keys []IndexedFactKey, q OpenNumericQuery) (*Condition, OpenResolveDecision, error) {
	var dec OpenResolveDecision
	if r == nil || len(keys) == 0 || math.IsNaN(q.Value) || math.IsInf(q.Value, 0) {
		dec.Method = "fallback"
		return nil, dec, nil
	}

	qUnit := canonicalSIUnit(q.Unit)
	factText := strings.TrimSpace(q.Fact)

	var cands []openCand
	for _, k := range keys {
		if scale, ok := openUnitConversionFactor(q.Unit, k.Unit, q.UnitConversions); ok {
			cands = append(cands, openCand{
				entry: openKeyEntry{
					raw:   k,
					unit:  canonicalSIUnit(k.Unit),
					label: humanizeFactKey(k.FactKey),
				},
				scale: scale,
			})
		}
	}

	// Universal fallback for non-SI custom units (e.g. "floor", "stars"):
	if len(cands) == 0 && strings.HasPrefix(qUnit.dim, "custom:") {
		for _, k := range keys {
			u := canonicalSIUnit(k.Unit)
			if u.dim == "count" {
				cands = append(cands, openCand{
					entry: openKeyEntry{
						raw:   k,
						unit:  u,
						label: humanizeFactKey(k.FactKey),
					},
					scale: 1,
				})
			}
		}
		if factText == "" {
			factText = qUnit.canon
		} else if !strings.Contains(strings.ToLower(factText), strings.ToLower(qUnit.canon)) {
			factText = qUnit.canon + " " + factText
		}
	}

	dec.CandidateKeys = len(cands)
	dec.QueryText = factText
	if len(cands) == 0 {
		dec.Method = "fallback"
		return nil, dec, nil
	}

	dominant, hasDominant := r.dominantByDocCount(cands)

	// Empty concept text -> frequency prior on self-identifying dimensions (zero ML).
	if factText == "" && len(q.FactVector) == 0 {
		if hasDominant && isSelfIdentifyingDim(qUnit.dim) {
			m := OpenKeyMatch{
				FactKey:    dominant.entry.raw.FactKey,
				StoredUnit: dominant.entry.raw.Unit,
				Scale:      dominant.scale,
				Similarity: 1.0,
			}
			dec.Method = "frequency_prior"
			dec.Matches = []OpenKeyMatch{m}
			return buildOpenNumericCondition([]OpenKeyMatch{m}, q), dec, nil
		}
		dec.Method = "fallback"
		return nil, dec, nil
	}

	// Embed candidate key labels (and query text if FactVector not precomputed).
	toEmbed := make([]string, 0, len(cands)+1)
	for _, c := range cands {
		toEmbed = append(toEmbed, c.entry.label)
	}
	if len(q.FactVector) == 0 && factText != "" {
		toEmbed = append(toEmbed, factText)
	}

	vecs, err := r.embedTexts(ctx, toEmbed)
	if err != nil {
		dec.Method = "fallback"
		return nil, dec, err
	}

	var qVec []float32
	if len(q.FactVector) > 0 {
		qVec = normalizeOpenVec(q.FactVector)
	} else {
		qk := strings.ToLower(strings.Join(strings.Fields(factText), " "))
		qVec = vecs[qk]
	}
	if len(qVec) == 0 {
		dec.Method = "fallback"
		return nil, dec, nil
	}

	type scored struct {
		c   openCand
		sim float64
	}
	scoredList := make([]scored, 0, len(cands))
	for _, c := range cands {
		ck := strings.ToLower(strings.Join(strings.Fields(c.entry.label), " "))
		cv := vecs[ck]
		if len(cv) == 0 {
			continue
		}
		scoredList = append(scoredList, scored{c: c, sim: openDot(qVec, cv)})
	}
	if len(scoredList) == 0 {
		dec.Method = "fallback"
		return nil, dec, nil
	}

	sort.Slice(scoredList, func(i, j int) bool {
		if scoredList[i].sim != scoredList[j].sim {
			return scoredList[i].sim > scoredList[j].sim
		}
		return scoredList[i].c.entry.raw.DocCount > scoredList[j].c.entry.raw.DocCount
	})

	bestSim := scoredList[0].sim
	runnerUp := -2.0
	if len(scoredList) > 1 {
		runnerUp = scoredList[1].sim
	}
	dec.BestSim = bestSim
	dec.RunnerUpSim = runnerUp

	minSim := r.cfg.MinKeySimilarity
	if qUnit.dim == "count" {
		minSim = r.cfg.MinCountSimilarity
	}

	if bestSim >= minSim {
		cutoff := math.Max(minSim, bestSim-r.cfg.SelfCompetingDelta)
		seenKey := make(map[string]struct{})
		type matchedCand struct {
			match    OpenKeyMatch
			docCount int
		}
		var matched []matchedCand
		for _, sc := range scoredList {
			if sc.sim < cutoff {
				break
			}
			if _, dup := seenKey[sc.c.entry.raw.FactKey]; dup {
				continue
			}
			seenKey[sc.c.entry.raw.FactKey] = struct{}{}
			matched = append(matched, matchedCand{
				match: OpenKeyMatch{
					FactKey:    sc.c.entry.raw.FactKey,
					StoredUnit: sc.c.entry.raw.Unit,
					Scale:      sc.c.scale,
					Similarity: sc.sim,
				},
				docCount: sc.c.entry.raw.DocCount,
			})
		}
		// If a min_<stem> / max_<stem> interval bound pair both tied within
		// SelfCompetingDelta, OR-ing them is logically unsound (an upper bound
		// max_X >= v would satisfy offers whose lower bound min_X > v). Keep
		// the more prevalent bound key by DocCount.
		if len(matched) > 1 {
			bestByStem := make(map[string]int, len(matched))
			for i, mc := range matched {
				stem, ok := boundPairStem(mc.match.FactKey)
				if !ok {
					continue
				}
				prevIdx, exists := bestByStem[stem]
				if !exists || mc.docCount > matched[prevIdx].docCount {
					bestByStem[stem] = i
				}
			}
			filtered := matched[:0]
			for i, mc := range matched {
				if stem, ok := boundPairStem(mc.match.FactKey); ok && bestByStem[stem] != i {
					continue
				}
				filtered = append(filtered, mc)
			}
			matched = filtered
		}
		if len(matched) > 0 {
			matches := make([]OpenKeyMatch, len(matched))
			for i, mc := range matched {
				matches[i] = mc.match
			}
			dec.Method = "embedding"
			dec.Matches = matches
			return buildOpenNumericCondition(matches, q), dec, nil
		}
	}

	dec.Method = "fallback"
	return nil, dec, nil
}

func (r *OpenNumericResolver) dominantByDocCount(cands []openCand) (openCand, bool) {
	byKey := make(map[string]int)
	rep := make(map[string]openCand)
	total := 0
	for _, c := range cands {
		k := c.entry.raw.FactKey
		byKey[k] += c.entry.raw.DocCount
		total += c.entry.raw.DocCount
		if prev, ok := rep[k]; !ok || c.entry.raw.DocCount > prev.entry.raw.DocCount {
			rep[k] = c
		}
	}
	if total == 0 {
		return openCand{}, false
	}
	var bestKey string
	bestCount := 0
	secondCount := 0
	for k, cnt := range byKey {
		if cnt > bestCount {
			secondCount = bestCount
			bestCount = cnt
			bestKey = k
		} else if cnt > secondCount {
			secondCount = cnt
		}
	}
	share := float64(bestCount) / float64(total)
	if share >= r.cfg.DominantPriorShare && (secondCount == 0 || bestCount >= 2*secondCount) {
		return rep[bestKey], true
	}
	return openCand{}, false
}

func isLowerBoundFactKey(key string) bool {
	k := strings.ToLower(strings.TrimSpace(key))
	return strings.HasPrefix(k, "min_") || strings.HasPrefix(k, "minimum_")
}

func boundPairStem(key string) (string, bool) {
	k := strings.ToLower(strings.TrimSpace(key))
	for _, prefix := range []string{"min_", "max_", "minimum_", "maximum_"} {
		if strings.HasPrefix(k, prefix) && len(k) > len(prefix) {
			return k[len(prefix):], true
		}
	}
	return "", false
}

func buildOpenNumericCondition(matches []OpenKeyMatch, q OpenNumericQuery) *Condition {
	var conds []*Condition
	op := strings.ToLower(strings.TrimSpace(q.Op))
	for _, m := range matches {
		val := q.Value * m.Scale
		// Lower-bound facts (min_*, e.g. min_rental_months, min_order_qty) represent
		// an offer's minimum threshold [fact_val, +Inf), so a requested value/start
		// satisfies the offer iff fact_val <= requested_val.
		if isLowerBoundFactKey(m.FactKey) {
			switch op {
			case "eq", "le", "lte", "ge", "gte":
				conds = append(conds, &Condition{FactKey: m.FactKey, Op: "lte", Value: val, Unit: m.StoredUnit})
			case "lt":
				conds = append(conds, &Condition{FactKey: m.FactKey, Op: "lt", Value: val, Unit: m.StoredUnit})
			case "between":
				hi := val
				if q.ValueMax != nil && !math.IsNaN(*q.ValueMax) && !math.IsInf(*q.ValueMax, 0) {
					hi = *q.ValueMax * m.Scale
				}
				conds = append(conds, &Condition{FactKey: m.FactKey, Op: "lte", Value: hi, Unit: m.StoredUnit})
			}
			continue
		}
		switch op {
		case "eq", "lt", "lte", "le", "gt", "gte", "ge":
			normOp := op
			if normOp == "le" {
				normOp = "lte"
			} else if normOp == "ge" {
				normOp = "gte"
			}
			conds = append(conds, &Condition{
				FactKey: m.FactKey,
				Op:      normOp,
				Value:   val,
				Unit:    m.StoredUnit,
			})
		case "between":
			if q.ValueMax != nil && !math.IsNaN(*q.ValueMax) && !math.IsInf(*q.ValueMax, 0) {
				lo, hi := val, *q.ValueMax*m.Scale
				if lo > hi {
					lo, hi = hi, lo
				}
				conds = append(conds, &Condition{
					And: []*Condition{
						{FactKey: m.FactKey, Op: "gte", Value: lo, Unit: m.StoredUnit},
						{FactKey: m.FactKey, Op: "lte", Value: hi, Unit: m.StoredUnit},
					},
				})
			}
		}
	}
	if len(conds) == 0 {
		return nil
	}
	if len(conds) == 1 {
		return conds[0]
	}
	return &Condition{Or: conds}
}

// NumericInterval represents a stored fact or query range [Min, Max] where
// nil Min means -Inf and nil Max means +Inf.
type NumericInterval struct {
	Min *float64
	Max *float64
}

// Intersects returns true iff [a.Min, a.Max] and [b.Min, b.Max] share at least one point.
func (a NumericInterval) Intersects(b NumericInterval) bool {
	if a.Max != nil && b.Min != nil && *a.Max < *b.Min {
		return false
	}
	if b.Max != nil && a.Min != nil && *b.Max < *a.Min {
		return false
	}
	return true
}

// QueryToInterval converts a comparison operator + value(s) into a NumericInterval.
func QueryToInterval(op string, val float64, valMax *float64) NumericInterval {
	v := val
	switch strings.ToLower(strings.TrimSpace(op)) {
	case "eq":
		return NumericInterval{Min: &v, Max: &v}
	case "le", "lte", "lt":
		return NumericInterval{Max: &v}
	case "ge", "gte", "gt":
		return NumericInterval{Min: &v}
	case "between":
		if valMax != nil {
			lo, hi := val, *valMax
			if lo > hi {
				lo, hi = hi, lo
			}
			return NumericInterval{Min: &lo, Max: &hi}
		}
		return NumericInterval{Min: &v, Max: &v}
	default:
		return NumericInterval{Min: &v, Max: &v}
	}
}

func isOpenFactCondition(c *Condition) bool {
	if c == nil {
		return false
	}
	return strings.TrimSpace(c.FactKey) == "" &&
		c.Vector == nil &&
		strings.TrimSpace(c.ContentHash) == "" &&
		len(c.And) == 0 && len(c.Or) == 0 && c.Not == nil &&
		strings.TrimSpace(c.Op) != "" && c.Value != nil
}

func isOpenCategoryCondition(c *Condition) bool {
	return c != nil && c.Vector != nil && c.Vector.ResolveCategory && len(c.Vector.Vector) > 0
}

func containsOpenFactQuery(c *Condition) bool {
	if c == nil {
		return false
	}
	if isOpenFactCondition(c) || isOpenCategoryCondition(c) {
		return true
	}
	if c.Not != nil && containsOpenFactQuery(c.Not) {
		return true
	}
	for _, ch := range c.And {
		if containsOpenFactQuery(ch) {
			return true
		}
	}
	for _, ch := range c.Or {
		if containsOpenFactQuery(ch) {
			return true
		}
	}
	return false
}

// IndexedCategoryValue represents one observed low-cardinality string value
// for a fact_key in the knowledge index (discovered automatically, zero schema).
type IndexedCategoryValue struct {
	FactKey  string
	Value    string // Normalized stored value (e.g. "apartment", "servicedapartment", "villa")
	Label    string // Humanized phrase for embedding (e.g. "serviced apartment")
	DocCount int
}

const (
	categoryMinValues      = 2
	categoryMaxValues      = 24
	categoryMinSimilarity  = 0.81
	categoryMinMargin      = 0.035
	categoryCompoundMinSim = 0.79
)

func humanizeCategoryValue(val string) string {
	s := strings.ToLower(strings.TrimSpace(val))
	s = strings.ReplaceAll(s, "_", " ")
	s = strings.ReplaceAll(s, "-", " ")
	// Split common concatenated compound words like "servicedapartment" -> "serviced apartment"
	// only when a clean word boundary isn't present; general fallback is the string itself.
	if strings.HasPrefix(s, "serviced") && len(s) > len("serviced") && s[len("serviced")] != ' ' {
		s = "serviced " + s[len("serviced"):]
	}
	return strings.Join(strings.Fields(s), " ")
}

func isPlausibleCategoryValue(val string) bool {
	s := strings.TrimSpace(val)
	if len(s) < 2 || len(s) > 40 {
		return false
	}
	if strings.Contains(s, "://") || strings.Contains(s, "/") || strings.Contains(s, "@") {
		return false
	}
	// Skip IDs / slugs with digits or country-code prefixes like "vn-da-nang".
	for _, r := range s {
		if r >= '0' && r <= '9' {
			return false
		}
	}
	if strings.Contains(s, "-") && len(strings.Split(s, "-")) >= 3 {
		return false
	}
	return true
}

func (s *Service) discoverCategoricalValues(ctx context.Context, sources []string) ([]IndexedCategoryValue, error) {
	type kv struct{ key, val string }
	byKeyVals := make(map[string]map[string]int)

	if s.scalarIdx != nil {
		if snap, err := s.scalarIdx.TrySync(ctx); err == nil && snap != nil {
			sourceAllowed := make(map[string]struct{}, len(sources))
			for _, src := range sources {
				sourceAllowed[src] = struct{}{}
			}
			docSeen := make(map[kv]map[uint32]struct{})
			for k, rows := range snap.byKey {
				for _, r := range rows {
					if (r.flags & scalarFlagHasText) == 0 {
						continue
					}
					if len(sourceAllowed) > 0 {
						src := snap.sources[snap.docSourceIdx[r.docIdx]]
						if _, ok := sourceAllowed[src]; !ok {
							continue
						}
					}
					if int(r.textIdx) >= len(snap.texts) {
						continue
					}
					v := snap.texts[r.textIdx]
					if !isPlausibleCategoryValue(v) {
						continue
					}
					pair := kv{key: k, val: v}
					if docSeen[pair] == nil {
						docSeen[pair] = make(map[uint32]struct{})
					}
					docSeen[pair][r.docIdx] = struct{}{}
				}
			}
			for pair, docs := range docSeen {
				if byKeyVals[pair.key] == nil {
					byKeyVals[pair.key] = make(map[string]int)
				}
				byKeyVals[pair.key][pair.val] = len(docs)
			}
		}
	}

	if len(byKeyVals) == 0 && s.pool != nil {
		var (
			rows interface {
				Next() bool
				Scan(...any) error
				Close()
			}
			err error
		)
		if len(sources) > 0 {
			rows, err = s.pool.Query(ctx, `
				SELECT f.fact_key, lower(btrim(f.value_text)), count(DISTINCT f.document_id)::int
				FROM document_facts f
				JOIN documents d ON d.id = f.document_id
				WHERE f.valid_to IS NULL AND f.value_text IS NOT NULL AND f.value_text <> ''
				  AND d.deleted_at IS NULL AND d.source = ANY($1::text[])
				GROUP BY 1, 2
			`, sources)
		} else {
			rows, err = s.pool.Query(ctx, `
				SELECT f.fact_key, lower(btrim(f.value_text)), count(DISTINCT f.document_id)::int
				FROM document_facts f
				JOIN documents d ON d.id = f.document_id
				WHERE f.valid_to IS NULL AND f.value_text IS NOT NULL AND f.value_text <> ''
				  AND d.deleted_at IS NULL
				GROUP BY 1, 2
			`)
		}
		if err != nil {
			return nil, fmt.Errorf("discover categorical values: %w", err)
		}
		defer rows.Close()
		for rows.Next() {
			var k, v string
			var cnt int
			if err := rows.Scan(&k, &v, &cnt); err != nil {
				return nil, err
			}
			if !isPlausibleCategoryValue(v) {
				continue
			}
			if byKeyVals[k] == nil {
				byKeyVals[k] = make(map[string]int)
			}
			byKeyVals[k][v] = cnt
		}
	}

	var out []IndexedCategoryValue
	for k, vals := range byKeyVals {
		if len(vals) < categoryMinValues || len(vals) > categoryMaxValues {
			continue
		}
		for v, cnt := range vals {
			out = append(out, IndexedCategoryValue{
				FactKey:  k,
				Value:    v,
				Label:    humanizeCategoryValue(v),
				DocCount: cnt,
			})
		}
	}
	return out, nil
}

// ResolveCategory resolves a query vector against observed low-cardinality
// categorical values using a strict similarity + margin gate so non-categorical
// concepts cleanly fall back to normal VectorPredicate search.
func (r *OpenNumericResolver) ResolveCategory(ctx context.Context, cats []IndexedCategoryValue, queryVec []float32) (*Condition, error) {
	if r == nil || len(cats) == 0 || len(queryVec) == 0 {
		return nil, nil
	}
	qVec := normalizeOpenVec(queryVec)
	labels := make([]string, 0, len(cats))
	for _, c := range cats {
		labels = append(labels, c.Label)
	}
	vecs, err := r.embedTexts(ctx, labels)
	if err != nil {
		return nil, err
	}

	type scoredCat struct {
		cat IndexedCategoryValue
		sim float64
	}
	scored := make([]scoredCat, 0, len(cats))
	for _, c := range cats {
		lk := strings.ToLower(strings.Join(strings.Fields(c.Label), " "))
		cv := vecs[lk]
		if len(cv) == 0 {
			continue
		}
		scored = append(scored, scoredCat{cat: c, sim: openDot(qVec, cv)})
	}
	if len(scored) == 0 {
		return nil, nil
	}
	sort.Slice(scored, func(i, j int) bool {
		if scored[i].sim != scored[j].sim {
			return scored[i].sim > scored[j].sim
		}
		return scored[i].cat.DocCount > scored[j].cat.DocCount
	})

	best := scored[0]
	if best.sim < categoryMinSimilarity {
		return nil, nil
	}

	// Find runner-up excluding compound specializations of the winning value
	// in the same fact_key (e.g. "serviced apartment" when "apartment" won).
	runnerUp := -2.0
	matchedVals := []string{best.cat.Value}
	for _, sc := range scored[1:] {
		isCompoundSibling := sc.cat.FactKey == best.cat.FactKey &&
			sc.cat.Value != best.cat.Value &&
			strings.Contains(sc.cat.Value, best.cat.Value) &&
			sc.sim >= categoryCompoundMinSim
		if isCompoundSibling {
			matchedVals = append(matchedVals, sc.cat.Value)
			continue
		}
		if sc.sim > runnerUp {
			runnerUp = sc.sim
		}
	}
	if runnerUp > -1.5 && (best.sim-runnerUp) < categoryMinMargin {
		return nil, nil
	}

	if len(matchedVals) == 1 {
		return &Condition{
			FactKey: best.cat.FactKey,
			Op:      "eq",
			Value:   matchedVals[0],
		}, nil
	}
	return &Condition{
		FactKey: best.cat.FactKey,
		Op:      "in",
		Value:   matchedVals,
	}, nil
}

func (s *Service) discoverIndexedFactKeys(ctx context.Context, sources []string) ([]IndexedFactKey, error) {
	// Fast in-memory path via scalarIndexSnapshot when warmed.
	if s.scalarIdx != nil {
		if snap, err := s.scalarIdx.TrySync(ctx); err == nil && snap != nil {
			sourceAllowed := make(map[string]struct{}, len(sources))
			for _, src := range sources {
				sourceAllowed[src] = struct{}{}
			}
			type ku struct{ key, unit string }
			docSets := make(map[ku]map[uint32]struct{})
			for k, rows := range snap.byKey {
				for _, r := range rows {
					if (r.flags & scalarFlagHasNum) == 0 {
						continue
					}
					if len(sourceAllowed) > 0 {
						src := snap.sources[snap.docSourceIdx[r.docIdx]]
						if _, ok := sourceAllowed[src]; !ok {
							continue
						}
					}
					u := ""
					if int(r.unitIdx) < len(snap.units) {
						u = snap.units[r.unitIdx]
					}
					pair := ku{key: k, unit: u}
					if docSets[pair] == nil {
						docSets[pair] = make(map[uint32]struct{})
					}
					docSets[pair][r.docIdx] = struct{}{}
				}
			}
			out := make([]IndexedFactKey, 0, len(docSets))
			for pair, docs := range docSets {
				out = append(out, IndexedFactKey{
					FactKey:  pair.key,
					Unit:     pair.unit,
					DocCount: len(docs),
				})
			}
			return out, nil
		}
	}

	if s.pool == nil {
		return nil, nil
	}
	var (
		rows interface {
			Next() bool
			Scan(...any) error
			Close()
		}
		err error
	)
	if len(sources) > 0 {
		rows, err = s.pool.Query(ctx, `
			SELECT f.fact_key, coalesce(f.value_unit, ''), count(DISTINCT f.document_id)::int
			FROM document_facts f
			JOIN documents d ON d.id = f.document_id
			WHERE f.valid_to IS NULL AND f.value_num IS NOT NULL AND d.deleted_at IS NULL
			  AND d.source = ANY($1::text[])
			GROUP BY 1, 2
		`, sources)
	} else {
		rows, err = s.pool.Query(ctx, `
			SELECT f.fact_key, coalesce(f.value_unit, ''), count(DISTINCT f.document_id)::int
			FROM document_facts f
			JOIN documents d ON d.id = f.document_id
			WHERE f.valid_to IS NULL AND f.value_num IS NOT NULL AND d.deleted_at IS NULL
			GROUP BY 1, 2
		`)
	}
	if err != nil {
		return nil, fmt.Errorf("discover indexed numeric fact keys: %w", err)
	}
	defer rows.Close()

	var out []IndexedFactKey
	for rows.Next() {
		var k IndexedFactKey
		if err := rows.Scan(&k.FactKey, &k.Unit, &k.DocCount); err != nil {
			return nil, err
		}
		out = append(out, k)
	}
	return out, nil
}

func (s *Service) getOpenNumericResolver() *OpenNumericResolver {
	s.openNumMu.Lock()
	defer s.openNumMu.Unlock()
	if s.openNumResolver == nil {
		s.openNumResolver = NewOpenNumericResolver(s.queryEmbedder, s.embeddingModel, s.embeddingDims, OpenResolverConfig{})
	}
	return s.openNumResolver
}

// ResolveOpenConditions resolves any open-schema FactQuery leaves in c against
// the current indexed numeric keys (useful for pre-compiling saved subscriptions).
func (s *Service) ResolveOpenConditions(ctx context.Context, c *Condition, sources []string, unitConversions map[string]map[string]float64) (*Condition, error) {
	return s.resolveOpenFactQueries(ctx, c, searchScope{
		sources:         normalizeSelectorList(sources),
		unitConversions: unitConversions,
	})
}

func (s *Service) resolveOpenFactQueries(ctx context.Context, c *Condition, scope searchScope) (*Condition, error) {
	if c == nil || !containsOpenFactQuery(c) {
		return c, nil
	}
	var (
		keysLoaded bool
		keys       []IndexedFactKey
		catsLoaded bool
		cats       []IndexedCategoryValue
	)
	resolver := s.getOpenNumericResolver()

	var walk func(node *Condition) (*Condition, error)
	walk = func(node *Condition) (*Condition, error) {
		if node == nil {
			return nil, nil
		}
		if len(node.And) > 0 {
			ch := make([]*Condition, len(node.And))
			for i, item := range node.And {
				r, err := walk(item)
				if err != nil {
					return nil, err
				}
				ch[i] = r
			}
			cp := *node
			cp.And = ch
			return &cp, nil
		}
		if len(node.Or) > 0 {
			ch := make([]*Condition, len(node.Or))
			for i, item := range node.Or {
				r, err := walk(item)
				if err != nil {
					return nil, err
				}
				ch[i] = r
			}
			cp := *node
			cp.Or = ch
			return &cp, nil
		}
		if node.Not != nil {
			r, err := walk(node.Not)
			if err != nil {
				return nil, err
			}
			cp := *node
			cp.Not = r
			return &cp, nil
		}
		if isOpenCategoryCondition(node) {
			if !catsLoaded {
				var err error
				cats, err = s.discoverCategoricalValues(ctx, scope.sources)
				if err != nil {
					return nil, err
				}
				catsLoaded = true
			}
			if resolved, err := resolver.ResolveCategory(ctx, cats, node.Vector.Vector); err == nil && resolved != nil {
				return resolved, nil
			}
			return node, nil
		}
		if !isOpenFactCondition(node) {
			return node, nil
		}
		if !keysLoaded {
			var err error
			keys, err = s.discoverIndexedFactKeys(ctx, scope.sources)
			if err != nil {
				return nil, err
			}
			keysLoaded = true
		}

		val, ok := toFloat64(node.Value)
		if !ok {
			return nil, fmt.Errorf("%w: open numeric condition requires numeric value", ErrInvalidInput)
		}
		resolved, _, err := resolver.Resolve(ctx, keys, OpenNumericQuery{
			Fact:            node.FactQuery,
			FactVector:      node.FactVector,
			Op:              node.Op,
			Value:           val,
			ValueMax:        node.ValueMax,
			Unit:            node.Unit,
			UnitConversions: scope.unitConversions,
		})
		if err != nil {
			return nil, err
		}
		if resolved != nil {
			return resolved, nil
		}

		// No indexed numeric key matched -> automatic VectorPredicate fallback when fallback info is present.
		var fbVec []float32
		if len(node.FallbackVector) > 0 {
			fbVec = node.FallbackVector
		} else if fbText := strings.TrimSpace(node.FallbackText); fbText != "" && s.queryEmbedder != nil {
			vecs, err := resolver.embedTexts(ctx, []string{fbText})
			if err == nil {
				fbVec = vecs[strings.ToLower(strings.Join(strings.Fields(fbText), " "))]
			}
		}
		if len(fbVec) > 0 {
			model := s.embeddingModel
			if model == "" {
				model = "embedding"
			}
			return &Condition{
				Vector: &VectorPredicate{
					TargetKind:    "fact",
					Model:         model,
					Vector:        fbVec,
					MinSimilarity: defaultNLMinSimilarity,
					TopK:          200,
				},
			}, nil
		}
		// Unmatched open numeric leaf with no fallback -> impossible exact condition.
		return &Condition{FactKey: "__unmatched_open_fact__", Op: "eq", Value: val}, nil
	}

	return walk(c)
}

func normalizeOpenVec(v []float32) []float32 {
	if len(v) == 0 {
		return nil
	}
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	norm := math.Sqrt(sum)
	if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
		return append([]float32(nil), v...)
	}
	out := make([]float32, len(v))
	inv := float32(1.0 / norm)
	for i, x := range v {
		out[i] = x * inv
	}
	return out
}

func openDot(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return -2.0
	}
	var dot float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
	}
	return dot
}
