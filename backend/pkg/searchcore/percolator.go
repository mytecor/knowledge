package searchcore

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

// Subscription defines a compiled continuous-query / saved-search subscription
// evaluated in memory against incoming DocumentSnapshots.
type Subscription struct {
	ID             string
	Sources        []string   // optional source allowlist (empty = all sources)
	Condition      *Condition // compiled exact and/or vector Condition tree
	NotMode        string     // "exclude" (default) or "kleene"
	IncludePartial bool
}

// SubscriptionMatch describes one subscription matched by an incoming document.
type SubscriptionMatch struct {
	SubscriptionID  string            `json:"subscription_id"`
	DocumentID      string            `json:"document_id"`
	State           MatchState        `json:"state"`
	Score           float64           `json:"score"`
	Partial         bool              `json:"partial,omitempty"`
	PositiveMatches int               `json:"positive_matches,omitempty"`
	Matches         []MatchedEvidence `json:"matches,omitempty"`
}

type compiledSub struct {
	sub     Subscription
	cond    *Condition
	sources map[string]struct{}
	notMode string
}

// Percolator reverse-matches an incoming DocumentSnapshot (its active facts and
// precomputed fact vectors) against registered Subscriptions in memory with
// zero database queries and zero ML calls.
type Percolator struct {
	mu   sync.Mutex
	subs map[string]compiledSub
	snap atomic.Pointer[[]compiledSub]
}

// NewPercolator creates an empty thread-safe Percolator.
func NewPercolator() *Percolator {
	p := &Percolator{
		subs: make(map[string]compiledSub),
	}
	empty := []compiledSub{}
	p.snap.Store(&empty)
	return p
}

func (p *Percolator) rebuildSnapshotLocked() {
	list := make([]compiledSub, 0, len(p.subs))
	for _, cs := range p.subs {
		list = append(list, cs)
	}
	p.snap.Store(&list)
}

func optimizePercolatorCondition(c *Condition) *Condition {
	if c == nil {
		return nil
	}
	if len(c.And) > 0 {
		children := make([]*Condition, len(c.And))
		for i, ch := range c.And {
			children[i] = optimizePercolatorCondition(ch)
		}
		sort.SliceStable(children, func(i, j int) bool {
			return percolatorCondCost(children[i]) < percolatorCondCost(children[j])
		})
		return &Condition{And: children}
	}
	if len(c.Or) > 0 {
		children := make([]*Condition, len(c.Or))
		for i, ch := range c.Or {
			children[i] = optimizePercolatorCondition(ch)
		}
		return &Condition{Or: children}
	}
	if c.Not != nil {
		return &Condition{Not: optimizePercolatorCondition(c.Not)}
	}
	return c
}

func percolatorCondCost(c *Condition) int {
	if c == nil {
		return 0
	}
	if c.Vector != nil {
		return 3
	}
	if c.Not != nil {
		if percolatorContainsVector(c.Not) {
			return 4
		}
		return 2
	}
	if len(c.And) > 0 || len(c.Or) > 0 {
		if percolatorContainsVector(c) {
			return 3
		}
		return 2
	}
	return 1 // cheap exact FactKey leaf
}

func percolatorContainsVector(c *Condition) bool {
	if c == nil {
		return false
	}
	if c.Vector != nil {
		return true
	}
	if c.Not != nil {
		return percolatorContainsVector(c.Not)
	}
	for _, ch := range c.And {
		if percolatorContainsVector(ch) {
			return true
		}
	}
	for _, ch := range c.Or {
		if percolatorContainsVector(ch) {
			return true
		}
	}
	return false
}

// Upsert registers or replaces a Subscription by ID.
func (p *Percolator) Upsert(sub Subscription) error {
	id := strings.TrimSpace(sub.ID)
	if id == "" {
		return fmt.Errorf("subscription id is required")
	}
	sub.ID = id
	notMode := strings.ToLower(strings.TrimSpace(sub.NotMode))
	if notMode == "" {
		notMode = NotModeExclude
	}
	if notMode != NotModeExclude && notMode != NotModeKleene {
		return fmt.Errorf("invalid subscription not_mode %q", sub.NotMode)
	}
	var srcSet map[string]struct{}
	if len(sub.Sources) > 0 {
		srcSet = make(map[string]struct{}, len(sub.Sources))
		for _, s := range sub.Sources {
			if trimmed := strings.TrimSpace(s); trimmed != "" {
				srcSet[trimmed] = struct{}{}
			}
		}
	}

	optCond := optimizePercolatorCondition(sub.Condition)

	p.mu.Lock()
	p.subs[id] = compiledSub{sub: sub, cond: optCond, sources: srcSet, notMode: notMode}
	p.rebuildSnapshotLocked()
	p.mu.Unlock()
	return nil
}

// Delete removes a Subscription by ID.
func (p *Percolator) Delete(id string) {
	p.mu.Lock()
	delete(p.subs, strings.TrimSpace(id))
	p.rebuildSnapshotLocked()
	p.mu.Unlock()
}

// Count returns the number of active subscriptions.
func (p *Percolator) Count() int {
	if s := p.snap.Load(); s != nil {
		return len(*s)
	}
	return 0
}

type docEvalCtx struct {
	facts      []FactView
	factsByKey map[string][]FactView
	vectors    map[string][]float32
}

// MatchDocument evaluates all active subscriptions against a single active DocumentSnapshot.
// Deleted documents return nil. Results are sorted deterministically by SubscriptionID.
func (p *Percolator) MatchDocument(snap DocumentSnapshot, vectors map[string][]float32) []SubscriptionMatch {
	if snap.DeletedAt != nil {
		return nil
	}

	subsPtr := p.snap.Load()
	if subsPtr == nil || len(*subsPtr) == 0 {
		return nil
	}
	subs := *subsPtr

	activeFacts := make([]FactView, 0, len(snap.Facts))
	factsByKey := make(map[string][]FactView, len(snap.Facts))
	for _, f := range snap.Facts {
		if f.ValidTo == nil {
			activeFacts = append(activeFacts, f)
			factsByKey[f.FactKey] = append(factsByKey[f.FactKey], f)
		}
	}
	dctx := &docEvalCtx{
		facts:      activeFacts,
		factsByKey: factsByKey,
		vectors:    vectors,
	}

	var matches []SubscriptionMatch
	for _, cs := range subs {
		if len(cs.sources) > 0 {
			if _, ok := cs.sources[snap.Source]; !ok {
				continue
			}
		}
		if cs.cond == nil {
			matches = append(matches, SubscriptionMatch{
				SubscriptionID: cs.sub.ID,
				DocumentID:     snap.DocumentID,
				State:          MatchMatched,
				Score:          1.0,
			})
			continue
		}
		out := evalDocCondition(cs.cond, dctx, cs.notMode)
		switch out.state {
		case MatchMatched:
			matches = append(matches, SubscriptionMatch{
				SubscriptionID:  cs.sub.ID,
				DocumentID:      snap.DocumentID,
				State:           MatchMatched,
				Score:           out.score,
				PositiveMatches: out.positiveMatches,
				Matches:         out.matches,
			})
		case MatchUnknown:
			if cs.sub.IncludePartial && out.positiveMatches > 0 {
				matches = append(matches, SubscriptionMatch{
					SubscriptionID:  cs.sub.ID,
					DocumentID:      snap.DocumentID,
					State:           MatchUnknown,
					Score:           out.score,
					Partial:         true,
					PositiveMatches: out.positiveMatches,
					Matches:         out.matches,
				})
			}
		}
	}

	sort.Slice(matches, func(i, j int) bool {
		return matches[i].SubscriptionID < matches[j].SubscriptionID
	})
	return matches
}

type docEvalOutcome struct {
	state           MatchState
	score           float64
	positiveMatches int
	matches         []MatchedEvidence
}

func evalDocCondition(c *Condition, dctx *docEvalCtx, notMode string) docEvalOutcome {
	if c == nil {
		return docEvalOutcome{state: MatchMatched, score: 1.0}
	}
	if len(c.And) > 0 {
		return evalDocAnd(c.And, dctx, notMode)
	}
	if len(c.Or) > 0 {
		return evalDocOr(c.Or, dctx, notMode)
	}
	if c.Not != nil {
		return evalDocNot(c.Not, dctx, notMode)
	}
	if c.Vector != nil {
		return evalDocVector(c.Vector, dctx.facts, dctx.vectors)
	}
	if strings.TrimSpace(c.FactKey) != "" {
		return evalDocTypedFact(c, dctx.factsByKey)
	}
	return docEvalOutcome{state: MatchUnknown}
}

func evalDocAnd(children []*Condition, dctx *docEvalCtx, notMode string) docEvalOutcome {
	state := MatchMatched
	var scoreSum float64
	scoreCount := 0
	posMatches := 0
	var allMatches []MatchedEvidence

	for _, ch := range children {
		out := evalDocCondition(ch, dctx, notMode)
		if out.state == MatchNotMatched {
			// Short-circuit: in Kleene K3, false AND anything is always false.
			return docEvalOutcome{state: MatchNotMatched}
		}
		allMatches = append(allMatches, out.matches...)
		posMatches += out.positiveMatches
		if out.state == MatchMatched {
			scoreSum += out.score
			scoreCount++
		} else if out.state == MatchUnknown && state == MatchMatched {
			state = MatchUnknown
		}
	}

	score := 0.0
	if scoreCount > 0 {
		score = scoreSum / float64(scoreCount)
	}
	return docEvalOutcome{
		state:           state,
		score:           score,
		positiveMatches: posMatches,
		matches:         allMatches,
	}
}

func evalDocOr(children []*Condition, dctx *docEvalCtx, notMode string) docEvalOutcome {
	state := MatchNotMatched
	bestScore := 0.0
	posMatches := 0
	var allMatches []MatchedEvidence

	for _, ch := range children {
		out := evalDocCondition(ch, dctx, notMode)
		if out.state == MatchMatched {
			state = MatchMatched
			if out.score > bestScore {
				bestScore = out.score
			}
			posMatches += out.positiveMatches
			allMatches = append(allMatches, out.matches...)
		} else if out.state == MatchUnknown && state == MatchNotMatched {
			state = MatchUnknown
		}
	}
	return docEvalOutcome{
		state:           state,
		score:           bestScore,
		positiveMatches: posMatches,
		matches:         allMatches,
	}
}

func evalDocNot(child *Condition, dctx *docEvalCtx, notMode string) docEvalOutcome {
	out := evalDocCondition(child, dctx, notMode)
	switch out.state {
	case MatchMatched:
		for i := range out.matches {
			out.matches[i].Polarity = Polarity("negative")
		}
		return docEvalOutcome{
			state:   MatchNotMatched,
			score:   0,
			matches: out.matches,
		}
	case MatchNotMatched:
		return docEvalOutcome{state: MatchMatched, score: 1.0}
	default:
		if notMode == NotModeExclude {
			return docEvalOutcome{state: MatchMatched, score: 1.0}
		}
		return docEvalOutcome{state: MatchUnknown}
	}
}

func evalDocVector(pred *VectorPredicate, facts []FactView, vectors map[string][]float32) docEvalOutcome {
	if pred == nil || len(pred.Vector) == 0 {
		return docEvalOutcome{state: MatchUnknown}
	}
	minSim := pred.MinSimilarity
	if minSim <= 0 {
		minSim = 0.65
	}
	qDims := int32(len(pred.Vector))

	var (
		bestPos    float64 = -2
		bestPosEv  *MatchedEvidence
		bestNeg    float64 = -2
		bestNegEv  *MatchedEvidence
		prefix     = strings.TrimSpace(pred.FactKeyPrefix)
		keyAllowed = pred.FactKeys
	)

	for _, f := range facts {
		if len(keyAllowed) > 0 && !slices.Contains(keyAllowed, f.FactKey) {
			continue
		}
		if prefix != "" && !strings.HasPrefix(f.FactKey, prefix) {
			continue
		}
		for _, ref := range f.Embeddings {
			if pred.Model != "" && ref.Model != pred.Model {
				continue
			}
			if ref.Dims != qDims {
				continue
			}
			fVec, ok := vectors[EmbeddingVectorKey(ref.Model, ref.Dims, ref.TextHash)]
			if !ok || len(fVec) != len(pred.Vector) {
				continue
			}
			sim := cosineSimilarity(fVec, pred.Vector)
			if sim < minSim {
				continue
			}
			sCopy := sim
			valText := ""
			if f.ValueText != nil {
				valText = *f.ValueText
			}
			ev := MatchedEvidence{
				FactID:     f.ID,
				FactKey:    f.FactKey,
				ValueText:  valText,
				Polarity:   f.Polarity,
				State:      MatchMatched,
				Similarity: &sCopy,
			}
			if f.Polarity == Polarity("negative") {
				if sim > bestNeg {
					bestNeg = sim
					ev.State = MatchNotMatched
					c := ev
					bestNegEv = &c
				}
			} else if sim > bestPos {
				bestPos = sim
				c := ev
				bestPosEv = &c
			}
		}
	}

	if bestPosEv != nil {
		return docEvalOutcome{
			state:           MatchMatched,
			score:           bestPos,
			positiveMatches: 1,
			matches:         []MatchedEvidence{*bestPosEv},
		}
	}
	if bestNegEv != nil {
		return docEvalOutcome{
			state:   MatchNotMatched,
			score:   0,
			matches: []MatchedEvidence{*bestNegEv},
		}
	}
	return docEvalOutcome{state: MatchUnknown}
}

func evalDocTypedFact(c *Condition, factsByKey map[string][]FactView) docEvalOutcome {
	key := strings.TrimSpace(c.FactKey)
	op := strings.ToLower(strings.TrimSpace(c.Op))
	if op == "" {
		op = "eq"
	}
	keyFacts := factsByKey[key]
	if len(keyFacts) == 0 {
		return docEvalOutcome{state: MatchUnknown}
	}
	for _, f := range keyFacts {
		if c.Unit != "" && (f.ValueUnit == nil || !strings.EqualFold(*f.ValueUnit, c.Unit)) {
			continue
		}
		if matchFactOp(f, op, c.Value) {
			valText := ""
			if f.ValueText != nil {
				valText = *f.ValueText
			}
			ev := MatchedEvidence{
				FactID:    f.ID,
				FactKey:   f.FactKey,
				ValueText: valText,
				Polarity:  f.Polarity,
				State:     MatchMatched,
			}
			if f.Polarity == Polarity("negative") {
				ev.State = MatchNotMatched
				return docEvalOutcome{state: MatchNotMatched, matches: []MatchedEvidence{ev}}
			}
			return docEvalOutcome{
				state:           MatchMatched,
				score:           1.0,
				positiveMatches: 1,
				matches:         []MatchedEvidence{ev},
			}
		}
	}
	return docEvalOutcome{state: MatchNotMatched}
}

func matchFactOp(f FactView, op string, target any) bool {
	if f.ValueNum != nil {
		if tv, ok := toFloat64(target); ok {
			v := *f.ValueNum
			switch op {
			case "eq":
				return v == tv
			case "neq":
				return v != tv
			case "gt":
				return v > tv
			case "gte":
				return v >= tv
			case "lt":
				return v < tv
			case "lte":
				return v <= tv
			}
		}
	}
	if f.ValueBool != nil {
		if bv, ok := target.(bool); ok {
			switch op {
			case "eq":
				return *f.ValueBool == bv
			case "neq":
				return *f.ValueBool != bv
			}
		}
	}
	if f.ValueText != nil {
		v := strings.TrimSpace(*f.ValueText)
		switch op {
		case "eq":
			if s, ok := target.(string); ok {
				return strings.EqualFold(v, strings.TrimSpace(s))
			}
		case "neq":
			if s, ok := target.(string); ok {
				return !strings.EqualFold(v, strings.TrimSpace(s))
			}
		case "contains":
			if s, ok := target.(string); ok {
				return strings.Contains(strings.ToLower(v), strings.ToLower(strings.TrimSpace(s)))
			}
		case "in":
			for _, item := range toStringSlice(target) {
				if strings.EqualFold(v, strings.TrimSpace(item)) {
					return true
				}
			}
		}
	}
	if f.ValueNum != nil && op == "in" {
		for _, item := range toFloatSlice(target) {
			if *f.ValueNum == item {
				return true
			}
		}
	}
	return false
}

func toFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case float32:
		return float64(x), true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	case int32:
		return float64(x), true
	default:
		return 0, false
	}
}

func toStringSlice(v any) []string {
	switch xs := v.(type) {
	case []string:
		return xs
	case []any:
		out := make([]string, 0, len(xs))
		for _, item := range xs {
			if s, ok := item.(string); ok {
				out = append(out, s)
			}
		}
		return out
	default:
		return nil
	}
}

func toFloatSlice(v any) []float64 {
	switch xs := v.(type) {
	case []float64:
		return xs
	case []any:
		out := make([]float64, 0, len(xs))
		for _, item := range xs {
			if f, ok := toFloat64(item); ok {
				out = append(out, f)
			}
		}
		return out
	default:
		return nil
	}
}

func cosineSimilarity(a, b []float32) float64 {
	var dot, normA, normB float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		dot += fa * fb
		normA += fa * fa
		normB += fb * fb
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}
