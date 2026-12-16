package knowledge

import (
	"context"
	"math"
	"strings"
	"sync"
	"unicode"

	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

// SemanticOpKind represents an operator class inferred via multilingual embeddings
// against universal English prototypes (zero hardcoded language dictionaries).
type SemanticOpKind string

const (
	SemanticOpNone SemanticOpKind = ""
	SemanticOpOr   SemanticOpKind = "or"
	SemanticOpNot  SemanticOpKind = "not"
	SemanticOpAnd  SemanticOpKind = "and"
	SemanticOpNoun SemanticOpKind = "noun"
	SemanticOpPrep SemanticOpKind = "prep"
)

// SemanticOperatorClassifier classifies short inter-span connector gaps and leading
// negation tokens in any language using EmbeddingGemma (RETRIEVAL_QUERY task_type)
// and 5 universal English prototype vectors (OR, NOT, AND, NOUN, PREP). Because it
// uses the same RETRIEVAL_QUERY task_type as search leaves, uncached operator
// candidates and uncached query leaves (including Span Reconciliation merge candidates)
// are embedded together in a single POST /v1/embeddings batch call.
type SemanticOperatorClassifier struct {
	embedder FactEmbedder
	model    string
	dims     int

	mu     sync.Mutex
	protos [][]float32 // [OR, NOT, AND, NOUN, PREP]
	cache  map[string]SemanticOpKind
}

var operatorPrototypes = []string{
	"or, either, alternatively",
	"without, not, no, excluding, absent",
	"and, also, plus",
	"object, room, furniture, appliance, feature",
	"on, in, at, to, from, of, for, about, with",
}

// NewSemanticOperatorClassifier constructs a zero-dictionary multilingual operator classifier.
func NewSemanticOperatorClassifier(embedder FactEmbedder, model string, dims int) *SemanticOperatorClassifier {
	if dims <= 0 {
		dims = llmclient.DefaultEmbeddingDims
	}
	return &SemanticOperatorClassifier{
		embedder: embedder,
		model:    strings.TrimSpace(model),
		dims:     dims,
		cache:    make(map[string]SemanticOpKind),
	}
}

// QueryVectorCache provides persistent read/write caching for RETRIEVAL_QUERY embeddings
// so repeated leaves and operator fragments are never recomputed across queries or restarts.
type QueryVectorCache interface {
	GetQueryVectors(ctx context.Context, model string, dims int32, taskType string, texts []string) (map[string][]float32, error)
	PutQueryVectors(ctx context.Context, model string, dims int32, taskType string, vectors map[string][]float32)
}

// CachedKind returns the cached operator class for a fragment, if already known.
func (c *SemanticOperatorClassifier) CachedKind(raw string) (SemanticOpKind, bool) {
	if c == nil {
		return SemanticOpNone, false
	}
	key := normalizeGapKey(raw)
	if key == "" {
		return SemanticOpNone, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	k, ok := c.cache[key]
	return k, ok
}

// ClassifyAndEmbedBatch resolves operator classifications for opTexts AND embeddings
// for leafTexts in ONE single POST /v1/embeddings (RETRIEVAL_QUERY) batch call for
// all cache misses (checking both in-memory operator cache and persistent QueryVectorCache).
func (c *SemanticOperatorClassifier) ClassifyAndEmbedBatch(
	ctx context.Context,
	opTexts []string,
	leafTexts []string,
	cachedLeafVectors map[string][]float32,
	vecCache QueryVectorCache,
) (map[string]SemanticOpKind, map[string][]float32, error) {
	opKinds := make(map[string]SemanticOpKind, len(opTexts))
	leafVecs := make(map[string][]float32, len(leafTexts))
	for k, v := range cachedLeafVectors {
		leafVecs[k] = v
	}
	if c == nil || c.embedder == nil || c.model == "" {
		return opKinds, leafVecs, nil
	}

	c.mu.Lock()
	needProtos := len(c.protos) != len(operatorPrototypes)
	protos := c.protos

	var missingOps []string
	seenOp := make(map[string]struct{}, len(opTexts))
	for _, raw := range opTexts {
		key := normalizeGapKey(raw)
		if key == "" {
			continue
		}
		if _, dup := seenOp[key]; dup {
			continue
		}
		seenOp[key] = struct{}{}
		if kind, ok := c.cache[key]; ok {
			opKinds[key] = kind
		} else {
			missingOps = append(missingOps, key)
		}
	}
	c.mu.Unlock()

	var missingLeaves []string
	seenLeaf := make(map[string]struct{}, len(leafTexts))
	for _, leaf := range leafTexts {
		leaf = strings.TrimSpace(leaf)
		if leaf == "" {
			continue
		}
		if _, dup := seenLeaf[leaf]; dup {
			continue
		}
		seenLeaf[leaf] = struct{}{}
		if _, ok := leafVecs[leaf]; !ok {
			missingLeaves = append(missingLeaves, leaf)
		}
	}

	// Check persistent QueryVectorCache (PostgreSQL query_embedding_cache) before calling /v1/embeddings.
	if vecCache != nil {
		var lookup []string
		if needProtos {
			lookup = append(lookup, operatorPrototypes...)
		}
		lookup = append(lookup, missingOps...)
		lookup = append(lookup, missingLeaves...)
		if len(lookup) > 0 {
			if persisted, err := vecCache.GetQueryVectors(ctx, c.model, int32(c.dims), llmclient.TaskTypeRetrievalQuery, lookup); err == nil && len(persisted) > 0 {
				if needProtos {
					allProtosFound := true
					loadedProtos := make([][]float32, len(operatorPrototypes))
					for i, p := range operatorPrototypes {
						v, ok := persisted[p]
						if !ok || len(v) != c.dims {
							allProtosFound = false
							break
						}
						loadedProtos[i] = v
					}
					if allProtosFound {
						protos = loadedProtos
						needProtos = false
						c.mu.Lock()
						c.protos = protos
						c.mu.Unlock()
					}
				}
				// Reuse persisted leaf vectors.
				remLeaves := missingLeaves[:0]
				for _, leaf := range missingLeaves {
					if v, ok := persisted[leaf]; ok && len(v) == c.dims {
						leafVecs[leaf] = v
					} else {
						remLeaves = append(remLeaves, leaf)
					}
				}
				missingLeaves = remLeaves

				// Reuse persisted operator vectors if prototypes are ready.
				if !needProtos {
					remOps := missingOps[:0]
					c.mu.Lock()
					for _, op := range missingOps {
						if v, ok := persisted[op]; ok && len(v) == c.dims {
							kind := scoreOperatorPrototypes(v, protos)
							c.cache[op] = kind
							opKinds[op] = kind
						} else {
							remOps = append(remOps, op)
						}
					}
					c.mu.Unlock()
					missingOps = remOps
				}
			}
		}
	}

	// Build one unified input slice: [prototypes..., missingOps..., missingLeaves...].
	var batchInput []string
	protoOffset := 0
	if needProtos {
		batchInput = append(batchInput, operatorPrototypes...)
	}
	opsOffset := len(batchInput)
	batchInput = append(batchInput, missingOps...)
	leavesOffset := len(batchInput)
	batchInput = append(batchInput, missingLeaves...)

	if len(batchInput) == 0 {
		return opKinds, leafVecs, nil
	}

	// Send in chunks of MaxEmbeddingBatchSize (normally just 1 single HTTP call).
	allVecs := make([][]float32, 0, len(batchInput))
	for start := 0; start < len(batchInput); start += llmclient.MaxEmbeddingBatchSize {
		end := min(start+llmclient.MaxEmbeddingBatchSize, len(batchInput))
		vecs, err := c.embedder.CreateEmbeddings(ctx, llmclient.EmbeddingsRequest{
			Model:      c.model,
			Input:      batchInput[start:end],
			Dimensions: c.dims,
			TaskType:   llmclient.TaskTypeRetrievalQuery,
		})
		if err != nil {
			return nil, nil, err
		}
		if len(vecs) != end-start {
			return nil, nil, nil
		}
		allVecs = append(allVecs, vecs...)
	}

	// Persist all newly computed RETRIEVAL_QUERY vectors so they are never recomputed.
	if vecCache != nil {
		toSave := make(map[string][]float32, len(batchInput))
		for i, text := range batchInput {
			toSave[text] = allVecs[i]
		}
		vecCache.PutQueryVectors(ctx, c.model, int32(c.dims), llmclient.TaskTypeRetrievalQuery, toSave)
	}

	if needProtos {
		protos = allVecs[protoOffset : protoOffset+len(operatorPrototypes)]
	}

	c.mu.Lock()
	if needProtos {
		c.protos = protos
	}
	for i, key := range missingOps {
		kind := scoreOperatorPrototypes(allVecs[opsOffset+i], protos)
		c.cache[key] = kind
		opKinds[key] = kind
	}
	c.mu.Unlock()

	for i, leaf := range missingLeaves {
		leafVecs[leaf] = allVecs[leavesOffset+i]
	}

	return opKinds, leafVecs, nil
}

// ClassifyBatch classifies short text fragments into SemanticOpKind.
func (c *SemanticOperatorClassifier) ClassifyBatch(ctx context.Context, texts []string) (map[string]SemanticOpKind, error) {
	kinds, _, err := c.ClassifyAndEmbedBatch(ctx, texts, nil, nil, nil)
	return kinds, err
}

func scoreOperatorPrototypes(vec []float32, protos [][]float32) SemanticOpKind {
	if len(protos) < 5 || len(vec) == 0 {
		return SemanticOpNone
	}
	sOr := cosineSim(vec, protos[0])
	sNot := cosineSim(vec, protos[1])
	sAnd := cosineSim(vec, protos[2])
	sNoun := cosineSim(vec, protos[3])
	sPrep := cosineSim(vec, protos[4])

	// With RETRIEVAL_QUERY, logical operators and prepositions separate cleanly from content nouns.
	if sNot > sOr && sNot > sAnd && sNot > sNoun && sNot > sPrep && (sNot-sNoun) >= 0.04 {
		return SemanticOpNot
	}
	if sOr > sNot && sOr > sAnd && sOr > sNoun && sOr > sPrep && (sOr-sAnd) >= 0.03 && (sOr-sNoun) >= 0.04 {
		return SemanticOpOr
	}
	if sPrep > sOr && sPrep > sNot && sPrep > sAnd && sPrep > sNoun && (sPrep-sAnd) >= 0.015 {
		return SemanticOpPrep
	}
	if sAnd > sOr && sAnd > sNot && sAnd > sNoun && sAnd > sPrep && (sAnd-sNoun) >= 0.03 {
		return SemanticOpAnd
	}
	return SemanticOpNoun
}

func cosineSim(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func normalizeGapKey(s string) string {
	fields := strings.FieldsFunc(strings.ToLower(strings.TrimSpace(s)), func(r rune) bool {
		return unicode.IsSpace(r) || r == ',' || r == ';' || r == '.' || r == '!' || r == '?' || r == '(' || r == ')'
	})
	return strings.Join(fields, " ")
}

type wordSpan struct {
	text  string
	start int
	end   int
}

// wordsInClausePrefix returns words immediately preceding spanStart down to startLimit
// or the nearest clause punctuation (',', ';', '(', ')').
func wordsInClausePrefix(runes []rune, startLimit, spanStart int) []wordSpan {
	if startLimit < 0 {
		startLimit = 0
	}
	if spanStart > len(runes) {
		spanStart = len(runes)
	}
	if spanStart <= startLimit {
		return nil
	}
	// Find nearest clause boundary before spanStart.
	bound := startLimit
	for i := spanStart - 1; i >= startLimit; i-- {
		r := runes[i]
		if r == ',' || r == ';' || isOpenParen(r) || isCloseParen(r) {
			bound = i + 1
			break
		}
	}

	var words []wordSpan
	i := bound
	for i < spanStart {
		for i < spanStart && (unicode.IsSpace(runes[i]) || runes[i] == '.' || runes[i] == '!' || runes[i] == '?') {
			i++
		}
		if i >= spanStart {
			break
		}
		s := i
		for i < spanStart && !unicode.IsSpace(runes[i]) && runes[i] != '.' && runes[i] != '!' && runes[i] != '?' {
			i++
		}
		words = append(words, wordSpan{
			text:  string(runes[s:i]),
			start: s,
			end:   i,
		})
	}
	return words
}

// recoverNegatedModifier expands a negated leaf leftwards to absorb uncovered modifier
// words sitting between the negation token and the leaf (e.g. "без ошибок базы" where
// GLiNER tagged only "базы" -> recovers "ошибок базы").
func recoverNegatedModifier(runes []rune, startLimit int, leaf *QueryAST, kinds map[string]SemanticOpKind) {
	if leaf == nil || leaf.Op != QueryOpFact {
		return
	}
	words := wordsInClausePrefix(runes, startLimit, leaf.Start)
	if len(words) < 2 {
		return
	}
	// Find the rightmost negation word in the clause prefix.
	negIdx := -1
	for i := len(words) - 1; i >= 0; i-- {
		if kinds[normalizeGapKey(words[i].text)] == SemanticOpNot {
			negIdx = i
			break
		}
	}
	if negIdx < 0 || negIdx == len(words)-1 {
		return
	}
	// Ensure all uncovered words between the negation token and the leaf are non-operators.
	for i := negIdx + 1; i < len(words); i++ {
		k := kinds[normalizeGapKey(words[i].text)]
		if k == SemanticOpAnd || k == SemanticOpOr || k == SemanticOpNot {
			return
		}
	}
	newStart := words[negIdx+1].start
	if newStart < leaf.Start && leaf.End <= len(runes) {
		expanded := strings.TrimSpace(string(runes[newStart:leaf.End]))
		if expanded != "" {
			leaf.Start = newStart
			leaf.Text = expanded
		}
	}
}

// collectRefinementCandidates collects all short operator candidate strings and all
// candidate leaf texts (including Span Reconciliation merge candidates and uncovered
// negated modifiers) so everything is embedded in ONE single RETRIEVAL_QUERY batch.
func collectRefinementCandidates(query string, ast *QueryAST, clf *SemanticOperatorClassifier) (opCandidates []string, leafCandidates []string, parenPrefixes []parenPrefix) {
	if ast == nil {
		return nil, nil, nil
	}
	runes := []rune(query)

	var walk func(*QueryAST, int)
	walk = func(n *QueryAST, prevEnd int) {
		if n == nil {
			return
		}
		if n.Op == QueryOpAnd {
			for i := 0; i+1 < len(n.Children); i++ {
				a, b := n.Children[i], n.Children[i+1]
				if a.End >= 0 && b.Start > a.End && b.Start <= len(runes) {
					gap := string(runes[a.End:b.Start])
					if !strings.ContainsAny(gap, ",;") {
						if k := normalizeGapKey(gap); k != "" && len(strings.Fields(k)) <= 2 {
							opCandidates = append(opCandidates, k)
							// Pre-include merged span candidate for PREP Span Reconciliation unless
							// the gap is already cached as an explicit boolean operator (AND/OR/NOT).
							cachedKind, known := clf.CachedKind(k)
							skipMerge := known && (cachedKind == SemanticOpAnd || cachedKind == SemanticOpOr || cachedKind == SemanticOpNot)
							if !skipMerge && a.Op == QueryOpFact && b.Op == QueryOpFact && a.Start >= 0 && b.End <= len(runes) {
								if merged := strings.TrimSpace(string(runes[a.Start:b.End])); merged != "" {
									leafCandidates = append(leafCandidates, merged)
								}
							}
						}
					}
				}
			}
			childPrev := prevEnd
			for _, ch := range n.Children {
				walk(ch, childPrev)
				if ch.End > childPrev {
					childPrev = ch.End
				}
			}
			return
		}
		if n.Op == QueryOpFact {
			leafCandidates = append(leafCandidates, n.Text)
			if first, rest := splitFirstWord(n.Text); first != "" && rest != "" {
				opCandidates = append(opCandidates, first)
				leafCandidates = append(leafCandidates, rest)
			}
		}
		if n.Op == QueryOpNot && len(n.Children) == 1 && n.Children[0].Op == QueryOpFact {
			ch := n.Children[0]
			if prev := wordImmediatelyBefore(runes, ch.Start); prev != "" {
				opCandidates = append(opCandidates, prev)
			}
			prefixWords := wordsInClausePrefix(runes, prevEnd, ch.Start)
			for i, w := range prefixWords {
				opCandidates = append(opCandidates, w.text)
				if i > 0 && ch.End <= len(runes) {
					if expanded := strings.TrimSpace(string(runes[w.start:ch.End])); expanded != "" {
						leafCandidates = append(leafCandidates, expanded)
					}
				}
			}
		}
		childPrev := prevEnd
		for _, ch := range n.Children {
			walk(ch, childPrev)
			if ch.End > childPrev {
				childPrev = ch.End
			}
		}
	}
	walk(ast, 0)

	parenPrefixes = extractParenPrefixWords(runes)
	for _, pw := range parenPrefixes {
		opCandidates = append(opCandidates, pw.word)
	}
	return opCandidates, leafCandidates, parenPrefixes
}

// refineASTWithEmbeddings uses the zero-dictionary multilingual operator classifier to:
//  1. Build arbitrary-depth recursive trees over balanced parentheses '(' ')' / '（' '）'.
//  2. Pair adjacent positive siblings separated by an OR connector into OR(A, B).
//  3. Detect a leading negation word inside a low-confidence positive leaf (e.g. "Без лестницы" -> NOT("лестницы")).
//  4. Cancel even-depth double negation (e.g. "NOT (NOT fridge)" -> "fridge").
//
// When includeLeafVectors is true, all uncached operator candidates and uncached query
// leaves are embedded together in ONE single RETRIEVAL_QUERY batch call.
func refineASTWithEmbeddings(
	ctx context.Context,
	query string,
	spans []QuerySpan,
	ast *QueryAST,
	clf *SemanticOperatorClassifier,
	includeLeafVectors bool,
	cachedLeafVectors map[string][]float32,
	vecCache QueryVectorCache,
) (*QueryAST, map[string][]float32) {
	if ast == nil || clf == nil {
		return ast, cachedLeafVectors
	}
	runes := []rune(query)
	parenPairs := findBalancedParenPairs(runes)

	// When the query contains balanced parentheses and we have polarity spans (no explicit
	// group spans), build an arbitrary-depth recursive AST directly from paren scopes +
	// GLiNER spans + EmbeddingGemma-classified connectors in one single batch.
	hasGroupSpans := false
	for _, s := range spans {
		if s.Kind == SpanKindAndGroup || s.Kind == SpanKindOrGroup || s.Kind == SpanKindNotGroup {
			hasGroupSpans = true
			break
		}
	}
	if len(parenPairs) > 0 && !hasGroupSpans {
		if recAST, vecs, ok := buildRecursiveParenAST(ctx, query, runes, spans, parenPairs, clf, includeLeafVectors, cachedLeafVectors, vecCache); ok {
			return recAST, vecs
		}
	}

	opCandidates, leafCandidates, parenPrefixWords := collectRefinementCandidates(query, ast, clf)
	if !includeLeafVectors {
		leafCandidates = nil
	}
	if len(opCandidates) == 0 && len(leafCandidates) == 0 {
		return ast, cachedLeafVectors
	}

	kinds, leafVecs, err := clf.ClassifyAndEmbedBatch(ctx, opCandidates, leafCandidates, cachedLeafVectors, vecCache)
	if err != nil {
		return ast, cachedLeafVectors
	}
	if len(kinds) == 0 {
		return ast, leafVecs
	}

	countNegationsAround := func(start, end int) int {
		count := 0
		for _, pw := range parenPrefixWords {
			if pw.openIdx < start && end <= pw.closeIdx && kinds[normalizeGapKey(pw.word)] == SemanticOpNot {
				count++
			}
		}
		if prev := wordImmediatelyBefore(runes, start); prev != "" && kinds[normalizeGapKey(prev)] == SemanticOpNot {
			count++
		}
		return count
	}

	var refine func(*QueryAST, bool, int) *QueryAST
	refine = func(n *QueryAST, underNot bool, prevEnd int) *QueryAST {
		if n == nil {
			return nil
		}
		switch n.Op {
		case QueryOpFact:
			// Only check for a leading negation word on low/medium-confidence leaves
			// (e.g. "Без лестницы" 0.63 or "без лестницы" 0.48); high-confidence positive
			// multi-word features (e.g. Vietnamese "ban công" 0.996 where "ban" is an
			// English homograph) must never be split.
			if !underNot && n.Confidence < 0.85 {
				if first, rest := splitFirstWord(n.Text); first != "" && rest != "" {
					if kinds[normalizeGapKey(first)] == SemanticOpNot {
						shift := len([]rune(n.Text)) - len([]rune(rest))
						return &QueryAST{
							Op:         QueryOpNot,
							Start:      n.Start,
							End:        n.End,
							Confidence: n.Confidence,
							Children: []*QueryAST{{
								Op:         QueryOpFact,
								Text:       rest,
								Start:      n.Start + shift,
								End:        n.End,
								Confidence: n.Confidence,
							}},
						}
					}
				}
			}
			return n

		case QueryOpNot:
			if len(n.Children) == 1 {
				ch := n.Children[0]
				if ch.Op == QueryOpFact {
					if negCount := countNegationsAround(ch.Start, ch.End); negCount >= 2 && negCount%2 == 0 {
						return ch
					}
					// Span Reconciliation: recover uncovered modifiers inside the negated clause
					// (e.g. "без ошибок базы" -> NOT("ошибок базы")).
					recoverNegatedModifier(runes, prevEnd, ch, kinds)
					if ch.Start < n.Start {
						n.Start = ch.Start
					}
				}
				n.Children[0] = refine(ch, true, prevEnd)
			}
			return n

		case QueryOpOr:
			childPrev := prevEnd
			for i, ch := range n.Children {
				n.Children[i] = refine(ch, underNot, childPrev)
				if ch.End > childPrev {
					childPrev = ch.End
				}
			}
			return n

		case QueryOpAnd:
			childPrev := prevEnd
			for i, ch := range n.Children {
				n.Children[i] = refine(ch, underNot, childPrev)
				if ch.End > childPrev {
					childPrev = ch.End
				}
			}

			// Span Reconciliation pass 1: merge consecutive positive fact leaves separated by
			// a PREP gap (e.g. "Лестница" + "на" + "второй этаж" -> "Лестница на второй этаж").
			reconciled := make([]*QueryAST, 0, len(n.Children))
			for i := 0; i < len(n.Children); {
				cur := n.Children[i]
				if cur.Op == QueryOpFact {
					mergedEnd := cur.End
					mergedConf := cur.Confidence
					j := i
					for j+1 < len(n.Children) && n.Children[j+1].Op == QueryOpFact {
						next := n.Children[j+1]
						if mergedEnd >= 0 && next.Start > mergedEnd && next.Start <= len(runes) {
							gap := string(runes[mergedEnd:next.Start])
							if !strings.ContainsAny(gap, ",;") && kinds[normalizeGapKey(gap)] == SemanticOpPrep {
								mergedEnd = next.End
								if next.Confidence > mergedConf {
									mergedConf = next.Confidence
								}
								j++
								continue
							}
						}
						break
					}
					if j > i && cur.Start >= 0 && mergedEnd <= len(runes) {
						if txt := strings.TrimSpace(string(runes[cur.Start:mergedEnd])); txt != "" {
							cur = &QueryAST{
								Op:         QueryOpFact,
								Text:       txt,
								Start:      cur.Start,
								End:        mergedEnd,
								Confidence: mergedConf,
							}
						}
					}
					reconciled = append(reconciled, cur)
					i = j + 1
					continue
				}
				reconciled = append(reconciled, cur)
				i++
			}

			// Pass 2: group consecutive positive siblings separated by an OR gap into OR(...).
			grouped := make([]*QueryAST, 0, len(reconciled))
			i := 0
			for i < len(reconciled) {
				cur := reconciled[i]
				if cur.Op == QueryOpNot {
					grouped = append(grouped, cur)
					i++
					continue
				}
				orRun := []*QueryAST{cur}
				for i+1 < len(reconciled) {
					next := reconciled[i+1]
					if next.Op == QueryOpNot {
						break
					}
					if cur.End >= 0 && next.Start > cur.End && next.Start <= len(runes) {
						gap := string(runes[cur.End:next.Start])
						if !strings.ContainsAny(gap, ",;") && kinds[normalizeGapKey(gap)] == SemanticOpOr {
							orRun = append(orRun, next)
							cur = next
							i++
							continue
						}
					}
					break
				}
				if len(orRun) == 1 {
					grouped = append(grouped, orRun[0])
				} else {
					grouped = append(grouped, &QueryAST{
						Op:       QueryOpOr,
						Start:    orRun[0].Start,
						End:      orRun[len(orRun)-1].End,
						Children: orRun,
					})
				}
				i++
			}
			if len(grouped) == 1 {
				return grouped[0]
			}
			n.Children = grouped
			return n
		}
		return n
	}

	return normalizeQueryAST(refine(ast, false, 0)), leafVecs
}

type parenPair struct {
	openIdx  int
	closeIdx int
}

func isOpenParen(r rune) bool  { return r == '(' || r == '（' }
func isCloseParen(r rune) bool { return r == ')' || r == '）' }

// findBalancedParenPairs returns all balanced '(' ... ')' (and fullwidth '（' ... '）') pairs.
func findBalancedParenPairs(runes []rune) []parenPair {
	var stack []int
	var pairs []parenPair
	for i, r := range runes {
		if isOpenParen(r) {
			stack = append(stack, i)
		} else if isCloseParen(r) && len(stack) > 0 {
			open := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			pairs = append(pairs, parenPair{openIdx: open, closeIdx: i})
		}
	}
	return pairs
}

// buildRecursiveParenAST recursively partitions the query by balanced parentheses of
// arbitrary depth, attaching GLiNER spans to their enclosing scope and classifying all
// inter-item connectors and paren prefix words in ONE single RETRIEVAL_QUERY batch.
func buildRecursiveParenAST(
	ctx context.Context,
	query string,
	runes []rune,
	rawSpans []QuerySpan,
	parenPairs []parenPair,
	clf *SemanticOperatorClassifier,
	includeLeafVectors bool,
	cachedLeafVectors map[string][]float32,
	vecCache QueryVectorCache,
) (*QueryAST, map[string][]float32, bool) {
	qLen := len(runes)

	// Deduplicate GLiNER spans by exact interval, keeping excluded > alternative > wanted,
	// and drop wider composite spans that strictly enclose >= 2 inner spans (parentheses
	// already define grouping).
	type interval struct{ start, end int }
	polarityRank := func(kind string) int {
		switch kind {
		case SpanKindExcluded, SpanKindExcludedCondition:
			return 3
		case SpanKindAlternative, SpanKindAlternativeCondition:
			return 2
		case SpanKindWanted, SpanKindWantedCondition, SpanKindFact:
			return 1
		default:
			return 0
		}
	}
	bestByIV := make(map[interval]QuerySpan, len(rawSpans))
	for _, s := range rawSpans {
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
		iv := interval{s.Start, s.End}
		if prev, exists := bestByIV[iv]; !exists || polarityRank(s.Kind) > polarityRank(prev.Kind) ||
			(polarityRank(s.Kind) == polarityRank(prev.Kind) && s.Confidence > prev.Confidence) {
			bestByIV[iv] = s
		}
	}
	allSpans := make([]QuerySpan, 0, len(bestByIV))
	for _, s := range bestByIV {
		allSpans = append(allSpans, s)
	}
	// Remove composite spans that strictly enclose >= 2 inner spans.
	atomicSpans := make([]QuerySpan, 0, len(allSpans))
	for i, s := range allSpans {
		enclosed := 0
		for j, other := range allSpans {
			if i == j {
				continue
			}
			if s.Start <= other.Start && other.End <= s.End && (other.Start > s.Start || other.End < s.End) {
				enclosed++
			}
		}
		if enclosed >= 2 {
			continue
		}
		atomicSpans = append(atomicSpans, s)
	}
	if len(atomicSpans) == 0 {
		return nil, cachedLeafVectors, false
	}

	// Helper: top-level balanced paren pairs directly inside [scopeStart, scopeEnd).
	topLevelParensIn := func(scopeStart, scopeEnd int) []parenPair {
		var inside []parenPair
		for _, p := range parenPairs {
			if p.openIdx >= scopeStart && p.closeIdx < scopeEnd {
				inside = append(inside, p)
			}
		}
		var top []parenPair
		for _, p := range inside {
			nested := false
			for _, other := range inside {
				if other.openIdx < p.openIdx && p.closeIdx < other.closeIdx {
					nested = true
					break
				}
			}
			if !nested {
				top = append(top, p)
			}
		}
		// Sort by openIdx ASC.
		for i := 1; i < len(top); i++ {
			for j := i; j > 0 && top[j].openIdx < top[j-1].openIdx; j-- {
				top[j], top[j-1] = top[j-1], top[j]
			}
		}
		return top
	}

	type scopeItem struct {
		isParen bool
		pair    parenPair
		span    QuerySpan
		start   int
		end     int
	}

	itemsInScope := func(scopeStart, scopeEnd int) []scopeItem {
		parens := topLevelParensIn(scopeStart, scopeEnd)
		items := make([]scopeItem, 0, len(parens)+len(atomicSpans))
		for _, p := range parens {
			items = append(items, scopeItem{isParen: true, pair: p, start: p.openIdx, end: p.closeIdx + 1})
		}
		for _, s := range atomicSpans {
			if s.Start < scopeStart || s.End > scopeEnd {
				continue
			}
			inParen := false
			for _, p := range parens {
				if s.Start >= p.openIdx && s.End <= p.closeIdx+1 {
					inParen = true
					break
				}
			}
			if !inParen {
				items = append(items, scopeItem{isParen: false, span: s, start: s.Start, end: s.End})
			}
		}
		for i := 1; i < len(items); i++ {
			for j := i; j > 0 && items[j].start < items[j-1].start; j-- {
				items[j], items[j-1] = items[j-1], items[j]
			}
		}
		return items
	}

	// Pass 1: Collect all operator candidates and leaf candidates across ALL nesting levels.
	var opCandidates []string
	var leafCandidates []string
	var collectScope func(int, int)
	collectScope = func(scopeStart, scopeEnd int) {
		items := itemsInScope(scopeStart, scopeEnd)
		for i, it := range items {
			if it.isParen {
				if prev := wordImmediatelyBeforeInRange(runes, scopeStart, it.pair.openIdx); prev != "" {
					opCandidates = append(opCandidates, prev)
				}
				collectScope(it.pair.openIdx+1, it.pair.closeIdx)
			} else {
				leafCandidates = append(leafCandidates, it.span.Text)
				if prev := wordImmediatelyBeforeInRange(runes, scopeStart, it.span.Start); prev != "" {
					opCandidates = append(opCandidates, prev)
				}
				if first, rest := splitFirstWord(it.span.Text); first != "" && rest != "" {
					opCandidates = append(opCandidates, first)
					leafCandidates = append(leafCandidates, rest)
				}
			}
			if i+1 < len(items) {
				next := items[i+1]
				if next.start > it.end {
					gap := string(runes[it.end:next.start])
					if !strings.ContainsAny(gap, ",;") {
						if k := normalizeGapKey(gap); k != "" && len(strings.Fields(k)) <= 2 {
							opCandidates = append(opCandidates, k)
						}
					}
				}
			}
		}
	}
	collectScope(0, qLen)

	if !includeLeafVectors {
		leafCandidates = nil
	}
	kinds, leafVecs, err := clf.ClassifyAndEmbedBatch(ctx, opCandidates, leafCandidates, cachedLeafVectors, vecCache)
	if err != nil {
		return nil, cachedLeafVectors, false
	}

	// Pass 2: Recursively assemble the AST from scopes using the classified operators.
	var buildScope func(int, int, bool) *QueryAST
	buildScope = func(scopeStart, scopeEnd int, underOuterNot bool) *QueryAST {
		items := itemsInScope(scopeStart, scopeEnd)
		if len(items) == 0 {
			return nil
		}

		type builtItem struct {
			node  *QueryAST
			start int
			end   int
			isAlt bool
		}
		built := make([]builtItem, 0, len(items))
		for _, it := range items {
			if it.isParen {
				prevWord := wordImmediatelyBeforeInRange(runes, scopeStart, it.pair.openIdx)
				hasNot := prevWord != "" && kinds[normalizeGapKey(prevWord)] == SemanticOpNot
				inner := buildScope(it.pair.openIdx+1, it.pair.closeIdx, underOuterNot || hasNot)
				if inner == nil {
					continue
				}
				node := inner
				if hasNot {
					node = &QueryAST{
						Op:       QueryOpNot,
						Start:    it.pair.openIdx,
						End:      it.pair.closeIdx + 1,
						Children: []*QueryAST{inner},
					}
				}
				built = append(built, builtItem{node: node, start: it.start, end: it.end})
				continue
			}

			s := it.span
			prevWord := wordImmediatelyBeforeInRange(runes, scopeStart, s.Start)
			hasLocalNot := prevWord != "" && kinds[normalizeGapKey(prevWord)] == SemanticOpNot
			isExcl := s.Kind == SpanKindExcluded || s.Kind == SpanKindExcludedCondition
			isAlt := s.Kind == SpanKindAlternative || s.Kind == SpanKindAlternativeCondition

			// Inside an outer NOT(...), ignore GLiNER's inherited excluded tag unless there
			// is an explicit local negation word right before this span inside the parens.
			negated := hasLocalNot || (isExcl && !underOuterNot)

			leafText := s.Text
			leafStart := s.Start
			if !negated && s.Confidence < 0.85 {
				if first, rest := splitFirstWord(s.Text); first != "" && rest != "" {
					if kinds[normalizeGapKey(first)] == SemanticOpNot {
						negated = true
						leafStart += len([]rune(s.Text)) - len([]rune(rest))
						leafText = rest
					}
				}
			}

			var node *QueryAST = &QueryAST{
				Op:         QueryOpFact,
				Text:       leafText,
				Start:      leafStart,
				End:        s.End,
				Confidence: s.Confidence,
			}
			if negated {
				node = &QueryAST{
					Op:         QueryOpNot,
					Start:      s.Start,
					End:        s.End,
					Confidence: s.Confidence,
					Children:   []*QueryAST{node},
				}
			}
			built = append(built, builtItem{node: node, start: it.start, end: it.end, isAlt: isAlt})
		}

		if len(built) == 0 {
			return nil
		}
		if len(built) == 1 {
			return built[0].node
		}

		// Group adjacent items separated by an OR connector (or tagged as alternative)
		// into OR(...), and combine top-level runs with AND.
		var andParts []*QueryAST
		i := 0
		for i < len(built) {
			orRun := []*QueryAST{built[i].node}
			curEnd := built[i].end
			curAlt := built[i].isAlt
			for i+1 < len(built) {
				next := built[i+1]
				gap := ""
				if next.start > curEnd && next.start <= len(runes) {
					gap = string(runes[curEnd:next.start])
				}
				hasComma := strings.ContainsAny(gap, ",;")
				isOrGap := !hasComma && kinds[normalizeGapKey(gap)] == SemanticOpOr
				isAltPair := !hasComma && curAlt && next.isAlt
				if isOrGap || isAltPair {
					orRun = append(orRun, next.node)
					curEnd = next.end
					curAlt = next.isAlt
					i++
					continue
				}
				break
			}
			if len(orRun) == 1 {
				andParts = append(andParts, orRun[0])
			} else {
				andParts = append(andParts, &QueryAST{
					Op:       QueryOpOr,
					Start:    orRun[0].Start,
					End:      orRun[len(orRun)-1].End,
					Children: orRun,
				})
			}
			i++
		}

		if len(andParts) == 1 {
			return andParts[0]
		}
		return &QueryAST{
			Op:       QueryOpAnd,
			Start:    andParts[0].Start,
			End:      andParts[len(andParts)-1].End,
			Children: andParts,
		}
	}

	root := normalizeQueryAST(buildScope(0, qLen, false))
	if root == nil {
		return nil, leafVecs, false
	}
	return root, leafVecs, true
}

func wordImmediatelyBeforeInRange(runes []rune, minIdx, pos int) string {
	j := pos - 1
	for j >= minIdx && unicode.IsSpace(runes[j]) {
		j--
	}
	if j < minIdx {
		return ""
	}
	if isOpenParen(runes[j]) || isCloseParen(runes[j]) || runes[j] == ',' || runes[j] == ';' {
		return ""
	}
	end := j + 1
	for j >= minIdx && !unicode.IsSpace(runes[j]) && !isOpenParen(runes[j]) && !isCloseParen(runes[j]) && runes[j] != ',' && runes[j] != ';' {
		j--
	}
	return strings.TrimSpace(string(runes[j+1 : end]))
}

func wordImmediatelyBefore(runes []rune, pos int) string {
	j := pos - 1
	for j >= 0 && unicode.IsSpace(runes[j]) {
		j--
	}
	if j < 0 {
		return ""
	}
	if runes[j] == '(' || runes[j] == ')' || runes[j] == ',' || runes[j] == ';' {
		return ""
	}
	end := j + 1
	for j >= 0 && !unicode.IsSpace(runes[j]) && runes[j] != '(' && runes[j] != ')' && runes[j] != ',' && runes[j] != ';' {
		j--
	}
	return strings.TrimSpace(string(runes[j+1 : end]))
}

func splitFirstWord(s string) (string, string) {
	trimmed := strings.TrimSpace(s)
	idx := strings.IndexFunc(trimmed, unicode.IsSpace)
	if idx <= 0 {
		return "", ""
	}
	first := strings.TrimSpace(trimmed[:idx])
	rest := strings.TrimSpace(trimmed[idx:])
	return first, rest
}

type parenPrefix struct {
	word     string
	openIdx  int
	closeIdx int
}

// extractParenPrefixWords finds balanced '(' ... ')' spans and the single word
// immediately preceding each '('.
func extractParenPrefixWords(runes []rune) []parenPrefix {
	var stack []int
	var pairs [][2]int
	for i, r := range runes {
		if r == '(' {
			stack = append(stack, i)
		} else if r == ')' && len(stack) > 0 {
			open := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			pairs = append(pairs, [2]int{open, i})
		}
	}

	var out []parenPrefix
	for _, p := range pairs {
		open, closeIdx := p[0], p[1]
		j := open - 1
		for j >= 0 && unicode.IsSpace(runes[j]) {
			j--
		}
		if j < 0 {
			continue
		}
		end := j + 1
		for j >= 0 && !unicode.IsSpace(runes[j]) && runes[j] != '(' && runes[j] != ')' && runes[j] != ',' && runes[j] != ';' {
			j--
		}
		word := strings.TrimSpace(string(runes[j+1 : end]))
		if word != "" {
			out = append(out, parenPrefix{
				word:     word,
				openIdx:  open,
				closeIdx: closeIdx,
			})
		}
	}
	return out
}
