package knowledge

import (
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"sync"
)

// QueryNodeOp represents a node operator in the parsed natural-language query AST.
type QueryNodeOp string

const (
	QueryOpFact QueryNodeOp = "fact"
	QueryOpAnd  QueryNodeOp = "and"
	QueryOpOr   QueryNodeOp = "or"
	QueryOpNot  QueryNodeOp = "not"
)

// QuerySpanKind constants match GLiNER2.5 entity labels supported by the AST builder.
const (
	// Explicit nested logical group labels (containment-based recursive AST).
	SpanKindFact     = "fact"
	SpanKindAndGroup = "and_group"
	SpanKindOrGroup  = "or_group"
	SpanKindNotGroup = "not_group"

	// Zero-shot multilingual polarity labels (domain-agnostic defaults + backward-compatible aliases).
	SpanKindWantedCondition      = "wanted condition"
	SpanKindExcludedCondition    = "excluded condition"
	SpanKindAlternativeCondition = "alternative condition"

	SpanKindWanted      = "wanted feature"
	SpanKindExcluded    = "excluded feature"
	SpanKindAlternative = "alternative feature"
)

const queryParseCacheMaxEntries = 256

// QuerySpan is a single labeled text span returned by GLiNER2.5 Multi.
// Start and End are 0-based Unicode rune (character) offsets: [Start, End).
type QuerySpan struct {
	Kind       string  `json:"kind"`
	Text       string  `json:"text"`
	Start      int     `json:"start"`
	End        int     `json:"end"`
	Confidence float64 `json:"confidence,omitempty"`
}

// QueryAST is a recursive boolean tree deterministically built from GLiNER2.5 spans.
type QueryAST struct {
	Op         QueryNodeOp `json:"op"`
	Text       string      `json:"text,omitempty"`
	Start      int         `json:"start,omitempty"`
	End        int         `json:"end,omitempty"`
	Confidence float64     `json:"confidence,omitempty"`
	Children   []*QueryAST `json:"children,omitempty"`
}

// Clone returns a deep copy of the QueryAST so cached trees are never mutated by callers.
func (a *QueryAST) Clone() *QueryAST {
	if a == nil {
		return nil
	}
	cp := *a
	if len(a.Children) > 0 {
		cp.Children = make([]*QueryAST, len(a.Children))
		for i, ch := range a.Children {
			cp.Children[i] = ch.Clone()
		}
	}
	return &cp
}

// GLiNERExtractor abstracts GLiNER2.5 inference calls used by GLiNERQueryParser.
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

// QueryParser parses a natural-language search query into a QueryAST.
type QueryParser interface {
	ParseQuery(ctx context.Context, query string) (*QueryAST, error)
}

type cachedASTEntry struct {
	key string
	ast *QueryAST
}

// GLiNERQueryParser parses natural-language queries in any language supported by
// GLiNER2.5 Multi using a single fast inference call, deterministic Go AST assembly
// (zero language-specific word dictionaries), and an in-memory LRU cache.
type GLiNERQueryParser struct {
	extractor    GLiNERExtractor
	threshold    float64
	schema       map[string]any
	opClassifier *SemanticOperatorClassifier

	cacheMu sync.Mutex
	cache   map[string]*list.Element
	recent  *list.List
}

// DefaultQueryParserSchema returns the compact, domain-agnostic GLiNER2.5 schema.
func DefaultQueryParserSchema() map[string]any {
	return map[string]any{
		"entities": []string{
			SpanKindWantedCondition,
			SpanKindExcludedCondition,
			SpanKindAlternativeCondition,
		},
	}
}

// NewGLiNERQueryParser constructs a GLiNER2.5-backed QueryParser.
func NewGLiNERQueryParser(extractor GLiNERExtractor, threshold float64) *GLiNERQueryParser {
	if threshold <= 0 || threshold > 1 {
		threshold = 0.25
	}
	return &GLiNERQueryParser{
		extractor: extractor,
		threshold: threshold,
		schema:    DefaultQueryParserSchema(),
		cache:     make(map[string]*list.Element),
		recent:    list.New(),
	}
}

// SetSchema overrides the GLiNER2.5 schema (for example, to use nested group labels
// fact/and_group/or_group/not_group with a fine-tuned model) and clears the AST cache.
func (p *GLiNERQueryParser) SetSchema(schema map[string]any) {
	if len(schema) == 0 {
		return
	}
	p.cacheMu.Lock()
	defer p.cacheMu.Unlock()
	p.schema = schema
	p.cache = make(map[string]*list.Element)
	p.recent = list.New()
}

// SetOperatorClassifier attaches an optional EmbeddingGemma-backed zero-dictionary
// operator refiner to improve OR / NOT / double-negation handling across all languages.
func (p *GLiNERQueryParser) SetOperatorClassifier(clf *SemanticOperatorClassifier) {
	p.cacheMu.Lock()
	defer p.cacheMu.Unlock()
	p.opClassifier = clf
	p.cache = make(map[string]*list.Element)
	p.recent = list.New()
}

// ParseQuery invokes GLiNER2.5 Multi once with include_spans=true (with LRU caching)
// and deterministically builds a recursive QueryAST in Go.
func (p *GLiNERQueryParser) ParseQuery(ctx context.Context, query string) (*QueryAST, error) {
	ast, _, err := p.parseInternal(ctx, query, false, nil, nil)
	return ast, err
}

// ParseQueryWithVectors parses the query AND embeds all uncached operator candidates
// and query leaves in a single unified RETRIEVAL_QUERY batch call when an operator
// classifier is attached. When vecCache is provided, cached RETRIEVAL_QUERY vectors
// are loaded before calling /v1/embeddings and all newly computed vectors are persisted.
func (p *GLiNERQueryParser) ParseQueryWithVectors(
	ctx context.Context,
	query string,
	cachedLeafVectors map[string][]float32,
	vecCache QueryVectorCache,
) (*QueryAST, map[string][]float32, error) {
	return p.parseInternal(ctx, query, true, cachedLeafVectors, vecCache)
}

func (p *GLiNERQueryParser) parseInternal(
	ctx context.Context,
	query string,
	includeLeafVectors bool,
	cachedLeafVectors map[string][]float32,
	vecCache QueryVectorCache,
) (*QueryAST, map[string][]float32, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, nil, fmt.Errorf("%w: query is required", ErrInvalidInput)
	}
	if p == nil || p.extractor == nil {
		return nil, nil, fmt.Errorf("query parser is not configured")
	}

	if cached := p.getCached(query); cached != nil {
		return cached, cachedLeafVectors, nil
	}

	// Universal prefix framing gives GLiNER2.5 clear search-filter context across all
	// languages (preserving multi-word phrases and negated groups). Offsets are shifted
	// back to the original query before AST construction.
	const queryPrefix = "Filter: "
	prefixRunes := len([]rune(queryPrefix))
	framed := queryPrefix + query

	raw, err := p.extractor.ExtractGLiNER(ctx, framed, p.schema, p.threshold, true, true)
	if err != nil {
		return nil, nil, fmt.Errorf("gliner query parse: %w", err)
	}

	rawSpans := ExtractQuerySpans(framed, raw)
	spans := make([]QuerySpan, 0, len(rawSpans))
	for _, s := range rawSpans {
		if s.End <= prefixRunes {
			continue
		}
		if s.Start < prefixRunes {
			s.Start = prefixRunes
		}
		s.Start -= prefixRunes
		s.End -= prefixRunes
		spans = append(spans, s)
	}

	ast, err := BuildQueryAST(query, spans)
	if err != nil {
		return nil, nil, err
	}
	leafVecs := cachedLeafVectors
	if p.opClassifier != nil {
		ast, leafVecs = refineASTWithEmbeddings(ctx, query, spans, ast, p.opClassifier, includeLeafVectors, cachedLeafVectors, vecCache)
	}

	p.putCached(query, ast)
	return ast.Clone(), leafVecs, nil
}

func (p *GLiNERQueryParser) getCached(key string) *QueryAST {
	p.cacheMu.Lock()
	defer p.cacheMu.Unlock()
	if el, ok := p.cache[key]; ok {
		p.recent.MoveToFront(el)
		return el.Value.(cachedASTEntry).ast.Clone()
	}
	return nil
}

func (p *GLiNERQueryParser) putCached(key string, ast *QueryAST) {
	p.cacheMu.Lock()
	defer p.cacheMu.Unlock()
	if el, ok := p.cache[key]; ok {
		el.Value = cachedASTEntry{key: key, ast: ast.Clone()}
		p.recent.MoveToFront(el)
		return
	}
	el := p.recent.PushFront(cachedASTEntry{key: key, ast: ast.Clone()})
	p.cache[key] = el
	for p.recent.Len() > queryParseCacheMaxEntries {
		back := p.recent.Back()
		if back == nil {
			break
		}
		delete(p.cache, back.Value.(cachedASTEntry).key)
		p.recent.Remove(back)
	}
}

// ExtractQuerySpans parses raw GLiNER2.5 JSON output into normalized QuerySpan values.
func ExtractQuerySpans(query string, raw map[string]any) []QuerySpan {
	if len(raw) == 0 {
		return nil
	}
	source := raw
	if entities, ok := raw["entities"].(map[string]any); ok {
		source = entities
	}

	queryRunes := []rune(query)
	var out []QuerySpan

	supportedKinds := []string{
		SpanKindFact,
		SpanKindAndGroup,
		SpanKindOrGroup,
		SpanKindNotGroup,
		SpanKindWantedCondition,
		SpanKindExcludedCondition,
		SpanKindAlternativeCondition,
		SpanKindWanted,
		SpanKindExcluded,
		SpanKindAlternative,
	}
	for _, kind := range supportedKinds {
		val, ok := source[kind]
		if !ok || val == nil {
			continue
		}
		items, ok := val.([]any)
		if !ok {
			continue
		}
		normalizedKind := normalizePolaritySpanKind(kind)
		for _, item := range items {
			span, valid := decodeQuerySpan(normalizedKind, item, query, queryRunes)
			if valid {
				out = append(out, span)
			}
		}
	}
	return out
}

func normalizePolaritySpanKind(kind string) string {
	switch kind {
	case SpanKindWantedCondition:
		return SpanKindWanted
	case SpanKindExcludedCondition:
		return SpanKindExcluded
	case SpanKindAlternativeCondition:
		return SpanKindAlternative
	default:
		return kind
	}
}

func decodeQuerySpan(kind string, item any, query string, queryRunes []rune) (QuerySpan, bool) {
	switch x := item.(type) {
	case string:
		txt := strings.TrimSpace(x)
		if txt == "" {
			return QuerySpan{}, false
		}
		start, end := findRuneSpan(query, txt)
		return QuerySpan{
			Kind:       kind,
			Text:       txt,
			Start:      start,
			End:        end,
			Confidence: 1.0,
		}, true
	case map[string]any:
		txt, _ := x["text"].(string)
		if txt == "" {
			txt, _ = x["label"].(string)
		}
		conf := 1.0
		if c, ok := asFloat64(x["confidence"]); ok {
			conf = c
		} else if c, ok := asFloat64(x["score"]); ok {
			conf = c
		}
		start, hasStart := asInt(x["start"])
		end, hasEnd := asInt(x["end"])

		if hasStart && hasEnd && start >= 0 && end <= len(queryRunes) && start < end {
			if strings.TrimSpace(txt) == "" {
				txt = string(queryRunes[start:end])
			}
		} else {
			txt = strings.TrimSpace(txt)
			if txt == "" {
				return QuerySpan{}, false
			}
			start, end = findRuneSpan(query, txt)
		}

		txt = strings.TrimSpace(txt)
		if txt == "" {
			return QuerySpan{}, false
		}
		return QuerySpan{
			Kind:       kind,
			Text:       txt,
			Start:      start,
			End:        end,
			Confidence: conf,
		}, true
	default:
		return QuerySpan{}, false
	}
}

func findRuneSpan(query, needle string) (int, int) {
	idx := strings.Index(query, needle)
	if idx < 0 {
		idx = strings.Index(strings.ToLower(query), strings.ToLower(needle))
	}
	if idx < 0 {
		return 0, len([]rune(query))
	}
	start := len([]rune(query[:idx]))
	end := start + len([]rune(needle))
	return start, end
}

func asInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		return int(n), true
	default:
		return 0, false
	}
}

// BuildQueryAST deterministically constructs a recursive boolean AST purely from
// GLiNER2.5 spans without any language-specific word dictionaries.
//
// Supports both:
//   - Nested group spans (fact, and_group, or_group, not_group) via [Start, End) containment
//   - Polarity spans (wanted feature, excluded feature, alternative feature)
func BuildQueryAST(query string, spans []QuerySpan) (*QueryAST, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, fmt.Errorf("%w: query is required", ErrInvalidInput)
	}
	qLen := len([]rune(query))

	hasGroupSpans := false
	hasPolaritySpans := false
	for _, s := range spans {
		switch s.Kind {
		case SpanKindAndGroup, SpanKindOrGroup, SpanKindNotGroup:
			hasGroupSpans = true
		case SpanKindWanted, SpanKindExcluded, SpanKindAlternative:
			hasPolaritySpans = true
		}
	}

	if hasPolaritySpans && !hasGroupSpans {
		return buildASTFromPolaritySpans(query, qLen, spans), nil
	}
	return buildASTFromGroupSpans(query, qLen, spans), nil
}

// buildASTFromPolaritySpans builds a language-agnostic AST from wanted/excluded/alternative spans.
// Precedence on identical or overlapping span intervals: excluded > alternative > wanted.
// If an excluded span lies inside an alternative span (e.g. alternative="без лестницы",
// excluded="лестницы"), the negated node NOT("лестницы") is promoted into the OR alternatives.
func buildASTFromPolaritySpans(query string, qLen int, spans []QuerySpan) *QueryAST {
	type interval struct {
		start int
		end   int
	}
	bestByInterval := make(map[interval]QuerySpan, len(spans))
	polarityRank := func(kind string) int {
		switch kind {
		case SpanKindExcluded:
			return 3
		case SpanKindAlternative:
			return 2
		case SpanKindWanted, SpanKindFact:
			return 1
		default:
			return 0
		}
	}

	for _, s := range spans {
		s.Text = strings.TrimSpace(s.Text)
		if s.Text == "" || polarityRank(s.Kind) == 0 {
			continue
		}
		if s.Start < 0 {
			s.Start = 0
		}
		if s.End > qLen {
			s.End = qLen
		}
		if s.End <= s.Start {
			continue
		}
		iv := interval{start: s.Start, end: s.End}
		prev, exists := bestByInterval[iv]
		if !exists || polarityRank(s.Kind) > polarityRank(prev.Kind) ||
			(polarityRank(s.Kind) == polarityRank(prev.Kind) && s.Confidence > prev.Confidence) {
			bestByInterval[iv] = s
		}
	}

	var (
		excludedSpans    []QuerySpan
		alternativeSpans []QuerySpan
		wantedSpans      []QuerySpan
	)
	for _, s := range bestByInterval {
		switch s.Kind {
		case SpanKindExcluded:
			excludedSpans = append(excludedSpans, s)
		case SpanKindAlternative:
			alternativeSpans = append(alternativeSpans, s)
		default:
			wantedSpans = append(wantedSpans, s)
		}
	}

	spansOverlap := func(a, b QuerySpan) bool {
		return a.Start < b.End && b.Start < a.End
	}

	// Track which excluded spans are marked as alternatives (overlapped by an alternative span).
	excludedIsAlt := make([]bool, len(excludedSpans))
	filteredAlts := make([]QuerySpan, 0, len(alternativeSpans))
	for _, alt := range alternativeSpans {
		overlappedExcluded := false
		for i, excl := range excludedSpans {
			if spansOverlap(alt, excl) {
				excludedIsAlt[i] = true
				overlappedExcluded = true
			}
		}
		if !overlappedExcluded {
			filteredAlts = append(filteredAlts, alt)
		}
	}

	// Drop wanted spans overlapped by any excluded or alternative span, while remembering
	// multiple inner wanted spans enclosed inside a wider excluded span (e.g.
	// excluded="холодильник и кондиционер" enclosing ["холодильник", "кондиционер"]
	// becomes NOT(AND("холодильник", "кондиционер"))).
	enclosedWantedByExcl := make([][]QuerySpan, len(excludedSpans))
	filteredWanted := make([]QuerySpan, 0, len(wantedSpans))
	for _, w := range wantedSpans {
		overlapped := false
		for i, excl := range excludedSpans {
			if spansOverlap(w, excl) {
				overlapped = true
				if excl.Start <= w.Start && w.End <= excl.End && (w.Start > excl.Start || w.End < excl.End) {
					enclosedWantedByExcl[i] = append(enclosedWantedByExcl[i], w)
				}
				break
			}
		}
		if !overlapped {
			for _, alt := range filteredAlts {
				if spansOverlap(w, alt) {
					overlapped = true
					break
				}
			}
		}
		if !overlapped {
			filteredWanted = append(filteredWanted, w)
		}
	}

	var (
		wanted       []*QueryAST
		alternatives []*QueryAST
		excluded     []*QueryAST
	)
	for _, s := range filteredWanted {
		wanted = append(wanted, &QueryAST{
			Op:         QueryOpFact,
			Text:       s.Text,
			Start:      s.Start,
			End:        s.End,
			Confidence: s.Confidence,
		})
	}
	for _, s := range filteredAlts {
		alternatives = append(alternatives, &QueryAST{
			Op:         QueryOpFact,
			Text:       s.Text,
			Start:      s.Start,
			End:        s.End,
			Confidence: s.Confidence,
		})
	}
	for i, s := range excludedSpans {
		var inner *QueryAST
		if len(enclosedWantedByExcl[i]) >= 2 {
			children := make([]*QueryAST, 0, len(enclosedWantedByExcl[i]))
			for _, w := range enclosedWantedByExcl[i] {
				children = append(children, &QueryAST{
					Op:         QueryOpFact,
					Text:       w.Text,
					Start:      w.Start,
					End:        w.End,
					Confidence: w.Confidence,
				})
			}
			sortASTChildren(children)
			inner = &QueryAST{
				Op:       QueryOpAnd,
				Start:    s.Start,
				End:      s.End,
				Children: children,
			}
		} else {
			inner = &QueryAST{
				Op:         QueryOpFact,
				Text:       s.Text,
				Start:      s.Start,
				End:        s.End,
				Confidence: s.Confidence,
			}
		}
		notNode := &QueryAST{
			Op:         QueryOpNot,
			Start:      s.Start,
			End:        s.End,
			Confidence: s.Confidence,
			Children:   []*QueryAST{inner},
		}
		if excludedIsAlt[i] {
			alternatives = append(alternatives, notNode)
		} else {
			excluded = append(excluded, notNode)
		}
	}

	sortASTChildren(wanted)
	sortASTChildren(alternatives)
	sortASTChildren(excluded)

	// If GLiNER tagged only the second option of "A or B" as alternative, pair it
	// with the immediately preceding wanted node into OR(A, B).
	if len(alternatives) == 1 && len(wanted) > 0 {
		alt := alternatives[0]
		pairIdx := -1
		for i, w := range wanted {
			if w.End <= alt.Start {
				pairIdx = i
			}
		}
		if pairIdx < 0 {
			pairIdx = len(wanted) - 1
		}
		alternatives = []*QueryAST{wanted[pairIdx], alt}
		wanted = append(wanted[:pairIdx], wanted[pairIdx+1:]...)
		sortASTChildren(alternatives)
	}

	var top []*QueryAST
	top = append(top, wanted...)
	if len(alternatives) == 1 {
		top = append(top, alternatives[0])
	} else if len(alternatives) > 1 {
		top = append(top, &QueryAST{
			Op:       QueryOpOr,
			Start:    alternatives[0].Start,
			End:      alternatives[len(alternatives)-1].End,
			Children: alternatives,
		})
	}
	top = append(top, excluded...)

	if len(top) == 0 {
		return &QueryAST{
			Op:         QueryOpFact,
			Text:       query,
			Start:      0,
			End:        qLen,
			Confidence: 1.0,
		}
	}
	if len(top) == 1 {
		return top[0]
	}

	sortASTChildren(top)
	return normalizeQueryAST(&QueryAST{
		Op:       QueryOpAnd,
		Start:    0,
		End:      qLen,
		Children: top,
	})
}

func buildASTFromGroupSpans(query string, qLen int, spans []QuerySpan) *QueryAST {
	type spanKey struct {
		kind  string
		start int
		end   int
	}
	dedup := make(map[spanKey]QuerySpan, len(spans))
	for _, s := range spans {
		s.Text = strings.TrimSpace(s.Text)
		if s.Text == "" {
			continue
		}
		if _, ok := spanKindToOp(s.Kind); !ok {
			continue
		}
		if s.Start < 0 {
			s.Start = 0
		}
		if s.End > qLen {
			s.End = qLen
		}
		if s.End <= s.Start {
			continue
		}
		key := spanKey{kind: s.Kind, start: s.Start, end: s.End}
		if prev, exists := dedup[key]; !exists || s.Confidence > prev.Confidence {
			dedup[key] = s
		}
	}

	if len(dedup) == 0 {
		return &QueryAST{
			Op:         QueryOpFact,
			Text:       query,
			Start:      0,
			End:        qLen,
			Confidence: 1.0,
		}
	}

	cleaned := make([]QuerySpan, 0, len(dedup))
	for _, s := range dedup {
		cleaned = append(cleaned, s)
	}

	sort.Slice(cleaned, func(i, j int) bool {
		a, b := cleaned[i], cleaned[j]
		if a.Start != b.Start {
			return a.Start < b.Start
		}
		if a.End != b.End {
			return a.End > b.End
		}
		return spanPriority(a.Kind) < spanPriority(b.Kind)
	})

	var (
		roots  []*QueryAST
		groups []*QueryAST
	)

	for _, s := range cleaned {
		op, _ := spanKindToOp(s.Kind)
		node := &QueryAST{
			Op:         op,
			Text:       s.Text,
			Start:      s.Start,
			End:        s.End,
			Confidence: s.Confidence,
		}

		parent := findTightestEnclosingGroup(groups, node)
		if parent != nil {
			parent.Children = append(parent.Children, node)
		} else {
			roots = append(roots, node)
		}

		if op != QueryOpFact {
			groups = append(groups, node)
		}
	}

	normalizedRoots := make([]*QueryAST, 0, len(roots))
	for _, r := range roots {
		if nr := normalizeQueryAST(r); nr != nil {
			normalizedRoots = append(normalizedRoots, nr)
		}
	}

	if len(normalizedRoots) == 0 {
		return &QueryAST{
			Op:         QueryOpFact,
			Text:       query,
			Start:      0,
			End:        qLen,
			Confidence: 1.0,
		}
	}
	if len(normalizedRoots) == 1 {
		return normalizedRoots[0]
	}

	sortASTChildren(normalizedRoots)
	return normalizeQueryAST(&QueryAST{
		Op:       QueryOpAnd,
		Start:    0,
		End:      qLen,
		Children: normalizedRoots,
	})
}

func spanKindToOp(kind string) (QueryNodeOp, bool) {
	switch kind {
	case SpanKindFact, SpanKindWanted:
		return QueryOpFact, true
	case SpanKindAndGroup:
		return QueryOpAnd, true
	case SpanKindOrGroup:
		return QueryOpOr, true
	case SpanKindNotGroup, SpanKindExcluded:
		return QueryOpNot, true
	default:
		return "", false
	}
}

func spanPriority(kind string) int {
	switch kind {
	case SpanKindNotGroup, SpanKindExcluded:
		return 0
	case SpanKindAndGroup:
		return 1
	case SpanKindOrGroup:
		return 2
	case SpanKindFact, SpanKindWanted:
		return 3
	default:
		return 4
	}
}

func findTightestEnclosingGroup(groups []*QueryAST, child *QueryAST) *QueryAST {
	var best *QueryAST
	bestLen := -1
	for _, g := range groups {
		if g.Start > child.Start || g.End < child.End {
			continue
		}
		if g.Start == child.Start && g.End == child.End && g.Op == child.Op {
			continue
		}
		spanLen := g.End - g.Start
		if best == nil || spanLen <= bestLen {
			best = g
			bestLen = spanLen
		}
	}
	return best
}

func normalizeQueryAST(n *QueryAST) *QueryAST {
	if n == nil {
		return nil
	}
	if n.Op == QueryOpFact {
		n.Text = strings.TrimSpace(n.Text)
		if n.Text == "" {
			return nil
		}
		n.Children = nil
		return n
	}

	children := make([]*QueryAST, 0, len(n.Children))
	for _, ch := range n.Children {
		if nc := normalizeQueryAST(ch); nc != nil {
			children = append(children, nc)
		}
	}
	sortASTChildren(children)

	switch n.Op {
	case QueryOpNot:
		if len(children) == 0 {
			leafText := strings.TrimSpace(n.Text)
			if leafText == "" {
				return nil
			}
			return &QueryAST{
				Op:         QueryOpNot,
				Start:      n.Start,
				End:        n.End,
				Confidence: n.Confidence,
				Children: []*QueryAST{{
					Op:         QueryOpFact,
					Text:       leafText,
					Start:      n.Start,
					End:        n.End,
					Confidence: n.Confidence,
				}},
			}
		}
		if len(children) == 1 {
			if children[0].Op == QueryOpNot && len(children[0].Children) == 1 {
				return children[0].Children[0]
			}
			return &QueryAST{
				Op:         QueryOpNot,
				Start:      n.Start,
				End:        n.End,
				Confidence: n.Confidence,
				Children:   children,
			}
		}
		return &QueryAST{
			Op:         QueryOpNot,
			Start:      n.Start,
			End:        n.End,
			Confidence: n.Confidence,
			Children: []*QueryAST{{
				Op:       QueryOpOr,
				Start:    n.Start,
				End:      n.End,
				Children: children,
			}},
		}

	case QueryOpAnd, QueryOpOr:
		flat := make([]*QueryAST, 0, len(children))
		for _, ch := range children {
			if ch.Op == n.Op {
				flat = append(flat, ch.Children...)
			} else {
				flat = append(flat, ch)
			}
		}
		if len(flat) == 0 {
			return nil
		}
		if len(flat) == 1 {
			return flat[0]
		}
		return &QueryAST{
			Op:         n.Op,
			Start:      n.Start,
			End:        n.End,
			Confidence: n.Confidence,
			Children:   flat,
		}
	default:
		return nil
	}
}

func sortASTChildren(children []*QueryAST) {
	sort.SliceStable(children, func(i, j int) bool {
		if children[i].Start != children[j].Start {
			return children[i].Start < children[j].Start
		}
		return children[i].End < children[j].End
	})
}

// Leaves returns deduplicated atomic fact leaf texts in deterministic traversal order.
func (a *QueryAST) Leaves() []string {
	if a == nil {
		return nil
	}
	var out []string
	seen := make(map[string]struct{})
	var visit func(*QueryAST)
	visit = func(n *QueryAST) {
		if n == nil {
			return
		}
		if n.Op == QueryOpFact {
			if _, ok := seen[n.Text]; !ok {
				seen[n.Text] = struct{}{}
				out = append(out, n.Text)
			}
			return
		}
		for _, ch := range n.Children {
			visit(ch)
		}
	}
	visit(a)
	return out
}

// CacheKey returns a deterministic persistent cache key incorporating the parser's
// model (when available), threshold, schema, operator classifier state, and query text.
func (p *GLiNERQueryParser) CacheKey(query string) string {
	p.cacheMu.Lock()
	schemaJSON, _ := json.Marshal(p.schema)
	hasOpClf := p.opClassifier != nil
	threshold := p.threshold
	p.cacheMu.Unlock()

	model := "default"
	if dm, ok := p.extractor.(interface{ DefaultModel() string }); ok {
		if m := strings.TrimSpace(dm.DefaultModel()); m != "" {
			model = m
		}
	}
	h := sha256.New()
	fmt.Fprintf(h, "gliner-v1|%s|%.4f|%v|%s|%s", model, threshold, hasOpClf, string(schemaJSON), strings.TrimSpace(query))
	return hex.EncodeToString(h.Sum(nil))
}

// ConditionBuildOptions configures conversion of a QueryAST into a Condition tree.
type ConditionBuildOptions struct {
	Model              string
	MinSimilarity      float64
	NegativeSimilarity float64
	TopK               int
	FactKeys           []string
	FactKeyPrefix      string
}

// ToCondition converts a QueryAST and precomputed leaf embeddings into an executable Condition tree.
func (a *QueryAST) ToCondition(vectors map[string][]float32, model string, minSimilarity float64, topK int) (*Condition, error) {
	return a.ToConditionWithOptions(vectors, ConditionBuildOptions{
		Model:              model,
		MinSimilarity:      minSimilarity,
		NegativeSimilarity: minSimilarity,
		TopK:               topK,
	})
}

// ToConditionWithOptions converts a QueryAST into a Condition tree with separate
// positive/negative similarity thresholds and optional fact_key scoping.
func (a *QueryAST) ToConditionWithOptions(vectors map[string][]float32, opts ConditionBuildOptions) (*Condition, error) {
	if opts.NegativeSimilarity <= 0 {
		opts.NegativeSimilarity = opts.MinSimilarity
	}
	return a.toConditionRec(vectors, opts, false)
}

func (a *QueryAST) toConditionRec(vectors map[string][]float32, opts ConditionBuildOptions, underNot bool) (*Condition, error) {
	if a == nil {
		return nil, fmt.Errorf("%w: nil query AST", ErrInvalidInput)
	}
	switch a.Op {
	case QueryOpFact:
		vec, ok := vectors[a.Text]
		if !ok || len(vec) == 0 {
			return nil, fmt.Errorf("missing embedding for query leaf %q", a.Text)
		}
		minSim := opts.MinSimilarity
		if underNot {
			minSim = opts.NegativeSimilarity
		}
		return &Condition{
			Vector: &VectorPredicate{
				TargetKind:    "fact",
				Model:         opts.Model,
				Vector:        vec,
				FactKeys:      opts.FactKeys,
				FactKeyPrefix: opts.FactKeyPrefix,
				MinSimilarity: minSim,
				TopK:          opts.TopK,
			},
		}, nil
	case QueryOpNot:
		if len(a.Children) != 1 {
			return nil, fmt.Errorf("%w: invalid NOT node with %d children", ErrInvalidInput, len(a.Children))
		}
		ch, err := a.Children[0].toConditionRec(vectors, opts, !underNot)
		if err != nil {
			return nil, err
		}
		return &Condition{Not: ch}, nil
	case QueryOpAnd:
		children := make([]*Condition, 0, len(a.Children))
		for _, c := range a.Children {
			cond, err := c.toConditionRec(vectors, opts, underNot)
			if err != nil {
				return nil, err
			}
			children = append(children, cond)
		}
		return &Condition{And: children}, nil
	case QueryOpOr:
		children := make([]*Condition, 0, len(a.Children))
		for _, c := range a.Children {
			cond, err := c.toConditionRec(vectors, opts, underNot)
			if err != nil {
				return nil, err
			}
			children = append(children, cond)
		}
		return &Condition{Or: children}, nil
	default:
		return nil, fmt.Errorf("%w: unsupported AST op %q", ErrInvalidInput, a.Op)
	}
}
