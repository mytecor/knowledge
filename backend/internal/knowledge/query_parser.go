package knowledge

import (
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"sync"
)

// QueryNodeOp represents a node operator in the parsed natural-language query AST.
type QueryNodeOp string

const (
	QueryOpFact QueryNodeOp = "fact"
	QueryOpCmp  QueryNodeOp = "cmp"
	QueryOpAnd  QueryNodeOp = "and"
	QueryOpOr   QueryNodeOp = "or"
	QueryOpNot  QueryNodeOp = "not"
)

const (
	queryParseCacheMaxEntries   = 256
	defaultQueryParserMaxTokens = 512
	llmQueryParserPromptVersion = "v1"
	maxParsedASTDepth           = 12
	maxParsedASTNodes           = 32
)

// QueryComparison represents a domain-agnostic numeric comparison leaf extracted
// from a natural-language query. Resolved dynamically against indexed (fact_key, unit)
// pairs by OpenNumericResolver with automatic semantic fallback.
type QueryComparison struct {
	Fact     string   `json:"fact,omitempty"`
	Op       string   `json:"op"`
	Value    float64  `json:"value"`
	ValueMax *float64 `json:"value_max,omitempty"`
	Unit     string   `json:"unit,omitempty"`
}

// Clone returns a deep copy of QueryComparison.
func (c *QueryComparison) Clone() *QueryComparison {
	if c == nil {
		return nil
	}
	cp := *c
	if c.ValueMax != nil {
		v := *c.ValueMax
		cp.ValueMax = &v
	}
	return &cp
}

// QueryAST is a recursive boolean tree parsed from a natural-language query.
type QueryAST struct {
	Op         QueryNodeOp      `json:"op"`
	Text       string           `json:"text,omitempty"`
	Cmp        *QueryComparison `json:"cmp,omitempty"`
	Start      int              `json:"start,omitempty"`
	End        int              `json:"end,omitempty"`
	Confidence float64          `json:"confidence,omitempty"`
	Children   []*QueryAST      `json:"children,omitempty"`
}

// Clone returns a deep copy of the QueryAST so cached trees are never mutated by callers.
func (a *QueryAST) Clone() *QueryAST {
	if a == nil {
		return nil
	}
	cp := *a
	if a.Cmp != nil {
		cp.Cmp = a.Cmp.Clone()
	}
	if len(a.Children) > 0 {
		cp.Children = make([]*QueryAST, len(a.Children))
		for i, ch := range a.Children {
			cp.Children[i] = ch.Clone()
		}
	}
	return &cp
}

// QueryChatCompleter abstracts OpenAI-compatible /v1/chat/completions calls used
// by LLMQueryParser.
type QueryChatCompleter interface {
	ChatCompletions(ctx context.Context, reqBody map[string]any) (string, error)
}

// QueryParser parses a natural-language search query into a QueryAST.
type QueryParser interface {
	ParseQuery(ctx context.Context, query string) (*QueryAST, error)
}

// QueryParserWithCacheKey is optionally implemented by QueryParser implementations
// that provide a deterministic cache key for persistent query_parser_cache storage.
type QueryParserWithCacheKey interface {
	QueryParser
	CacheKey(query string) string
}

// LLMQueryParserConfig configures LLMQueryParser behavior.
type LLMQueryParserConfig struct {
	Model          string
	Temperature    *float64
	MaxTokens      int
	ResponseFormat string // "json_schema" (default) | "json_object"
	SystemPrompt   string // optional override for default universal system prompt
}

type cachedASTEntry struct {
	key string
	ast *QueryAST
}

// LLMQueryParser parses natural-language queries in any language and domain into
// a structured QueryAST (boolean and/or/not, semantic/categorical fact leaves, and
// open-schema numeric cmp leaves) using an OpenAI-compatible Chat Completions LLM
// with structured output and an in-memory LRU cache.
type LLMQueryParser struct {
	client         QueryChatCompleter
	model          string
	temperature    float64
	maxTokens      int
	responseFormat string
	systemPrompt   string

	cacheMu sync.Mutex
	cache   map[string]*list.Element
	recent  *list.List
}

const defaultUniversalQueryParserSystemPrompt = `You are a domain-agnostic multilingual search query parser.
Convert the user's natural-language search query into a boolean AST JSON object with a flat node table: {"root": <int>, "nodes": [...]}.

Node types (op):
- "and": all children must match (children: 2+ node IDs).
- "or": any child may match (children: 2+ node IDs).
- "not": negation of a single child (children: exactly 1 node ID).
- "fact": atomic semantic or categorical search condition. Set "text" to the concise atomic phrase in the query's language. Keep multi-word concepts intact (e.g. "washing machine", "sea view", "лестница на второй этаж"). Strip logical/negation words ("and", "or", "not", "without", "no", "и", "или", "без", "не") from "text" and represent them via "and"/"or"/"not" nodes.
- "cmp": numeric comparison condition. Set:
  - "fact": short attribute name (e.g. "price", "area", "distance to sea", "bedrooms", "year", "mileage", "weight"), or "" if implicit from the unit (e.g. currency -> "").
  - "cmp_op": one of "eq", "neq", "gt", "gte", "lt", "lte", "between".
  - "value": numeric value (expand shorthand like 500k -> 500000, 1.5m -> 1500000 for currency/counts; keep 1.5 with unit "km" for distances).
  - "value_max": upper bound number when cmp_op is "between", otherwise null.
  - "unit": normalized unit when present ("USD", "EUR", "RUB", "VND", "GBP", "JPY", "m", "km", "cm", "m2", "min", "h", "days", "weeks", "months", "years", "hp", "kw"), or "" for dimensionless counts.
  - "text": original short phrase from the query as semantic fallback.

Rules:
1. Preserve parenthesized grouping and logical precedence (not > and > or).
2. Negation over alternatives like "without A or B" / "без A и B" means neither A nor B: not(or(A, B)) or and(not(A), not(B)).
3. For a simple single-concept query, return a single "fact" (or "cmp") node as root.
4. Output ONLY valid JSON matching the schema. Do not add explanations or markdown.`

// UniversalQueryASTJSONSchema returns the strict OpenAI json_schema response_format
// for flat-table QueryAST generation (avoiding recursive $ref for broad provider compatibility).
func UniversalQueryASTJSONSchema() map[string]any {
	return map[string]any{
		"type": "json_schema",
		"json_schema": map[string]any{
			"name":   "knowledge_query_ast",
			"strict": true,
			"schema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"root", "nodes"},
				"properties": map[string]any{
					"root": map[string]any{"type": "integer"},
					"nodes": map[string]any{
						"type": "array",
						"items": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"id", "op", "children", "text", "fact", "cmp_op", "value", "value_max", "unit"},
							"properties": map[string]any{
								"id": map[string]any{"type": "integer"},
								"op": map[string]any{
									"type": "string",
									"enum": []string{"fact", "cmp", "and", "or", "not"},
								},
								"children": map[string]any{
									"type":  []string{"array", "null"},
									"items": map[string]any{"type": "integer"},
								},
								"text": map[string]any{"type": []string{"string", "null"}},
								"fact": map[string]any{"type": []string{"string", "null"}},
								"cmp_op": map[string]any{
									"type": []string{"string", "null"},
									"enum": []any{"eq", "neq", "gt", "gte", "lt", "lte", "between", nil},
								},
								"value":     map[string]any{"type": []string{"number", "null"}},
								"value_max": map[string]any{"type": []string{"number", "null"}},
								"unit":      map[string]any{"type": []string{"string", "null"}},
							},
						},
					},
				},
			},
		},
	}
}

// NewLLMQueryParser constructs an LLM-backed universal QueryParser.
func NewLLMQueryParser(client QueryChatCompleter, cfg LLMQueryParserConfig) *LLMQueryParser {
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		if dm, ok := client.(interface{ DefaultModel() string }); ok {
			model = strings.TrimSpace(dm.DefaultModel())
		}
	}
	temp := 0.0
	if cfg.Temperature != nil {
		temp = *cfg.Temperature
	}
	maxTokens := cfg.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultQueryParserMaxTokens
	}
	respFmt := strings.ToLower(strings.TrimSpace(cfg.ResponseFormat))
	if respFmt != "json_object" {
		respFmt = "json_schema"
	}
	sysPrompt := strings.TrimSpace(cfg.SystemPrompt)
	if sysPrompt == "" {
		sysPrompt = defaultUniversalQueryParserSystemPrompt
	}
	return &LLMQueryParser{
		client:         client,
		model:          model,
		temperature:    temp,
		maxTokens:      maxTokens,
		responseFormat: respFmt,
		systemPrompt:   sysPrompt,
		cache:          make(map[string]*list.Element),
		recent:         list.New(),
	}
}

// ParseQuery invokes the configured LLM once with structured JSON output (with LRU caching)
// and validates/normalizes the returned QueryAST.
func (p *LLMQueryParser) ParseQuery(ctx context.Context, query string) (*QueryAST, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, fmt.Errorf("%w: query is required", ErrInvalidInput)
	}
	if p == nil || p.client == nil {
		return nil, fmt.Errorf("query parser is not configured")
	}

	if cached := p.getCached(query); cached != nil {
		return cached, nil
	}

	reqBody := map[string]any{
		"messages": []map[string]string{
			{"role": "system", "content": p.systemPrompt},
			{"role": "user", "content": query},
		},
		"temperature": p.temperature,
		"max_tokens":  p.maxTokens,
	}
	if p.model != "" {
		reqBody["model"] = p.model
	}
	if p.responseFormat == "json_object" {
		reqBody["response_format"] = map[string]any{"type": "json_object"}
	} else {
		reqBody["response_format"] = UniversalQueryASTJSONSchema()
	}

	content, err := p.client.ChatCompletions(ctx, reqBody)
	if err != nil {
		return nil, fmt.Errorf("llm query parse: %w", err)
	}

	ast, err := DecodeLLMQueryAST(content, query)
	if err != nil {
		return nil, fmt.Errorf("llm query parse decode: %w", err)
	}

	p.putCached(query, ast)
	return ast.Clone(), nil
}

// CacheKey returns a deterministic persistent cache key incorporating the parser's
// model, response format, prompt version, and query text.
func (p *LLMQueryParser) CacheKey(query string) string {
	model := p.model
	if model == "" {
		model = "default"
	}
	promptHash := sha256.Sum256([]byte(p.systemPrompt))
	h := sha256.New()
	fmt.Fprintf(h, "llm-%s|%s|%s|%x|%s", llmQueryParserPromptVersion, model, p.responseFormat, promptHash[:6], strings.TrimSpace(query))
	return hex.EncodeToString(h.Sum(nil))
}

func (p *LLMQueryParser) getCached(key string) *QueryAST {
	p.cacheMu.Lock()
	defer p.cacheMu.Unlock()
	if el, ok := p.cache[key]; ok {
		p.recent.MoveToFront(el)
		return el.Value.(cachedASTEntry).ast.Clone()
	}
	return nil
}

func (p *LLMQueryParser) putCached(key string, ast *QueryAST) {
	if ast == nil {
		return
	}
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
		entry := back.Value.(cachedASTEntry)
		delete(p.cache, entry.key)
		p.recent.Remove(back)
	}
}

type flatQueryASTPayload struct {
	Root  *int                `json:"root"`
	Nodes []flatQueryASTNode  `json:"nodes"`
}

type flatQueryASTNode struct {
	ID       int      `json:"id"`
	Op       string   `json:"op"`
	Children []int    `json:"children,omitempty"`
	Text     *string  `json:"text,omitempty"`
	Fact     *string  `json:"fact,omitempty"`
	CmpOp    *string  `json:"cmp_op,omitempty"`
	Value    *float64 `json:"value,omitempty"`
	ValueMax *float64 `json:"value_max,omitempty"`
	Unit     *string  `json:"unit,omitempty"`
}

// DecodeLLMQueryAST decodes an LLM JSON response (either the canonical flat
// {"root", "nodes"} representation or a direct recursive QueryAST object) into a
// validated, normalized *QueryAST.
func DecodeLLMQueryAST(rawContent, fallbackQuery string) (*QueryAST, error) {
	cleaned := stripMarkdownJSONFence(rawContent)
	if cleaned == "" {
		return nil, fmt.Errorf("empty llm response")
	}

	// 1. Try canonical flat indexed node table {"root": int, "nodes": [...]}.
	var flat flatQueryASTPayload
	if err := json.Unmarshal([]byte(cleaned), &flat); err == nil && flat.Root != nil && len(flat.Nodes) > 0 {
		ast, err := buildASTFromFlatNodes(*flat.Root, flat.Nodes)
		if err != nil {
			return nil, err
		}
		norm := normalizeQueryAST(ast)
		if norm == nil {
			return fallbackSingleFactAST(fallbackQuery)
		}
		return norm, nil
	}

	// 2. Resilient fallback: direct recursive QueryAST JSON {"op": "...", ...}.
	var direct QueryAST
	if err := json.Unmarshal([]byte(cleaned), &direct); err == nil && strings.TrimSpace(string(direct.Op)) != "" {
		budget := maxParsedASTNodes
		if err := validateDecodedRecursiveAST(&direct, 0, &budget); err != nil {
			return nil, err
		}
		norm := normalizeQueryAST(&direct)
		if norm == nil {
			return fallbackSingleFactAST(fallbackQuery)
		}
		return norm, nil
	}

	return nil, fmt.Errorf("invalid query AST JSON")
}

func fallbackSingleFactAST(query string) (*QueryAST, error) {
	q := strings.TrimSpace(query)
	if q == "" {
		return nil, fmt.Errorf("%w: empty query AST", ErrInvalidInput)
	}
	return &QueryAST{Op: QueryOpFact, Text: q}, nil
}

func buildASTFromFlatNodes(rootID int, nodes []flatQueryASTNode) (*QueryAST, error) {
	if len(nodes) > maxParsedASTNodes {
		return nil, fmt.Errorf("query AST exceeds max nodes (%d > %d)", len(nodes), maxParsedASTNodes)
	}
	byID := make(map[int]flatQueryASTNode, len(nodes))
	for _, n := range nodes {
		if _, dup := byID[n.ID]; dup {
			return nil, fmt.Errorf("duplicate AST node id %d", n.ID)
		}
		byID[n.ID] = n
	}
	if _, ok := byID[rootID]; !ok {
		return nil, fmt.Errorf("root node id %d not found in nodes", rootID)
	}

	visiting := make(map[int]bool, len(nodes))
	var build func(id, depth int) (*QueryAST, error)
	build = func(id, depth int) (*QueryAST, error) {
		if depth > maxParsedASTDepth {
			return nil, fmt.Errorf("query AST exceeds max depth %d", maxParsedASTDepth)
		}
		if visiting[id] {
			return nil, fmt.Errorf("cycle detected at AST node id %d", id)
		}
		n, ok := byID[id]
		if !ok {
			return nil, fmt.Errorf("missing child AST node id %d", id)
		}
		visiting[id] = true
		defer delete(visiting, id)

		op := QueryNodeOp(strings.ToLower(strings.TrimSpace(n.Op)))
		switch op {
		case QueryOpFact:
			txt := ""
			if n.Text != nil {
				txt = strings.TrimSpace(*n.Text)
			}
			if txt == "" && n.Fact != nil {
				txt = strings.TrimSpace(*n.Fact)
			}
			return &QueryAST{Op: QueryOpFact, Text: txt}, nil

		case QueryOpCmp:
			cmpOp := ""
			if n.CmpOp != nil {
				cmpOp = normalizeCmpOp(*n.CmpOp)
			}
			if cmpOp == "" || n.Value == nil || math.IsNaN(*n.Value) || math.IsInf(*n.Value, 0) {
				// Graceful degradation: if LLM emitted a malformed cmp with text, fall back to fact leaf.
				if n.Text != nil && strings.TrimSpace(*n.Text) != "" {
					return &QueryAST{Op: QueryOpFact, Text: strings.TrimSpace(*n.Text)}, nil
				}
				return nil, fmt.Errorf("invalid cmp node %d: missing op or finite value", id)
			}
			val := *n.Value
			var valMax *float64
			if cmpOp == "between" {
				if n.ValueMax == nil || math.IsNaN(*n.ValueMax) || math.IsInf(*n.ValueMax, 0) {
					if n.Text != nil && strings.TrimSpace(*n.Text) != "" {
						return &QueryAST{Op: QueryOpFact, Text: strings.TrimSpace(*n.Text)}, nil
					}
					return nil, fmt.Errorf("invalid between cmp node %d: missing value_max", id)
				}
				vmax := *n.ValueMax
				if val > vmax {
					val, vmax = vmax, val
				}
				valMax = &vmax
			}
			fact := ""
			if n.Fact != nil {
				fact = strings.TrimSpace(*n.Fact)
			}
			unit := ""
			if n.Unit != nil {
				unit = strings.TrimSpace(*n.Unit)
			}
			txt := ""
			if n.Text != nil {
				txt = strings.TrimSpace(*n.Text)
			}
			return &QueryAST{
				Op:   QueryOpCmp,
				Text: txt,
				Cmp: &QueryComparison{
					Fact:     fact,
					Op:       cmpOp,
					Value:    val,
					ValueMax: valMax,
					Unit:     unit,
				},
			}, nil

		case QueryOpNot:
			if len(n.Children) == 0 {
				return nil, fmt.Errorf("not node %d has no children", id)
			}
			children := make([]*QueryAST, 0, len(n.Children))
			for _, cid := range n.Children {
				ch, err := build(cid, depth+1)
				if err != nil {
					return nil, err
				}
				children = append(children, ch)
			}
			if len(children) == 1 {
				return &QueryAST{Op: QueryOpNot, Children: children}, nil
			}
			return &QueryAST{
				Op: QueryOpNot,
				Children: []*QueryAST{{
					Op:       QueryOpAnd,
					Children: children,
				}},
			}, nil

		case QueryOpAnd, QueryOpOr:
			if len(n.Children) == 0 {
				return nil, fmt.Errorf("%s node %d has no children", op, id)
			}
			children := make([]*QueryAST, 0, len(n.Children))
			for _, cid := range n.Children {
				ch, err := build(cid, depth+1)
				if err != nil {
					return nil, err
				}
				children = append(children, ch)
			}
			return &QueryAST{Op: op, Children: children}, nil

		default:
			return nil, fmt.Errorf("unsupported AST node op %q at id %d", n.Op, id)
		}
	}

	return build(rootID, 0)
}

func validateDecodedRecursiveAST(node *QueryAST, depth int, budget *int) error {
	if node == nil {
		return fmt.Errorf("nil AST node")
	}
	if depth > maxParsedASTDepth {
		return fmt.Errorf("query AST exceeds max depth %d", maxParsedASTDepth)
	}
	if *budget < 1 {
		return fmt.Errorf("query AST exceeds max nodes %d", maxParsedASTNodes)
	}
	*budget--

	node.Op = QueryNodeOp(strings.ToLower(strings.TrimSpace(string(node.Op))))
	switch node.Op {
	case QueryOpFact:
		return nil
	case QueryOpCmp:
		if node.Cmp == nil {
			return fmt.Errorf("cmp node missing cmp payload")
		}
		node.Cmp.Op = normalizeCmpOp(node.Cmp.Op)
		if node.Cmp.Op == "" || math.IsNaN(node.Cmp.Value) || math.IsInf(node.Cmp.Value, 0) {
			return fmt.Errorf("invalid cmp node")
		}
		if node.Cmp.Op == "between" {
			if node.Cmp.ValueMax == nil || math.IsNaN(*node.Cmp.ValueMax) || math.IsInf(*node.Cmp.ValueMax, 0) {
				return fmt.Errorf("between cmp node missing value_max")
			}
			if node.Cmp.Value > *node.Cmp.ValueMax {
				v := node.Cmp.Value
				node.Cmp.Value = *node.Cmp.ValueMax
				*node.Cmp.ValueMax = v
			}
		}
		return nil
	case QueryOpNot, QueryOpAnd, QueryOpOr:
		for _, ch := range node.Children {
			if err := validateDecodedRecursiveAST(ch, depth+1, budget); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("unsupported AST op %q", node.Op)
	}
}

func normalizeCmpOp(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "eq", "=", "==":
		return "eq"
	case "neq", "!=", "<>":
		return "neq"
	case "gt", ">":
		return "gt"
	case "gte", ">=":
		return "gte"
	case "lt", "<":
		return "lt"
	case "lte", "<=":
		return "lte"
	case "between":
		return "between"
	default:
		return ""
	}
}

func normalizeQueryAST(n *QueryAST) *QueryAST {
	if n == nil {
		return nil
	}
	switch n.Op {
	case QueryOpFact:
		txt := strings.TrimSpace(n.Text)
		if txt == "" {
			return nil
		}
		return &QueryAST{
			Op:         QueryOpFact,
			Text:       txt,
			Start:      n.Start,
			End:        n.End,
			Confidence: n.Confidence,
		}

	case QueryOpCmp:
		if n.Cmp == nil {
			if txt := strings.TrimSpace(n.Text); txt != "" {
				return &QueryAST{Op: QueryOpFact, Text: txt}
			}
			return nil
		}
		cmp := n.Cmp.Clone()
		cmp.Op = normalizeCmpOp(cmp.Op)
		cmp.Fact = strings.TrimSpace(cmp.Fact)
		cmp.Unit = strings.TrimSpace(cmp.Unit)
		if cmp.Op == "" || math.IsNaN(cmp.Value) || math.IsInf(cmp.Value, 0) {
			if txt := strings.TrimSpace(n.Text); txt != "" {
				return &QueryAST{Op: QueryOpFact, Text: txt}
			}
			return nil
		}
		if cmp.Op == "between" {
			if cmp.ValueMax == nil || math.IsNaN(*cmp.ValueMax) || math.IsInf(*cmp.ValueMax, 0) {
				if txt := strings.TrimSpace(n.Text); txt != "" {
					return &QueryAST{Op: QueryOpFact, Text: txt}
				}
				return nil
			}
			if cmp.Value > *cmp.ValueMax {
				v := cmp.Value
				cmp.Value = *cmp.ValueMax
				*cmp.ValueMax = v
			}
		} else {
			cmp.ValueMax = nil
		}
		return &QueryAST{
			Op:         QueryOpCmp,
			Text:       strings.TrimSpace(n.Text),
			Cmp:        cmp,
			Start:      n.Start,
			End:        n.End,
			Confidence: n.Confidence,
		}

	case QueryOpNot:
		children := make([]*QueryAST, 0, len(n.Children))
		for _, ch := range n.Children {
			if norm := normalizeQueryAST(ch); norm != nil {
				children = append(children, norm)
			}
		}
		if len(children) == 0 {
			return nil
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
				Op:       QueryOpAnd,
				Children: children,
			}},
		}

	case QueryOpAnd, QueryOpOr:
		flat := make([]*QueryAST, 0, len(n.Children))
		for _, ch := range n.Children {
			norm := normalizeQueryAST(ch)
			if norm == nil {
				continue
			}
			if norm.Op == n.Op {
				flat = append(flat, norm.Children...)
			} else {
				flat = append(flat, norm)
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

// Leaves returns deduplicated texts that require query embeddings in deterministic
// traversal order (fact leaf texts, cmp attribute names, and cmp fallback texts).
func (a *QueryAST) Leaves() []string {
	if a == nil {
		return nil
	}
	var out []string
	seen := make(map[string]struct{})
	add := func(raw string) {
		txt := strings.TrimSpace(raw)
		if txt == "" {
			return
		}
		if _, ok := seen[txt]; ok {
			return
		}
		seen[txt] = struct{}{}
		out = append(out, txt)
	}
	var visit func(*QueryAST)
	visit = func(n *QueryAST) {
		if n == nil {
			return
		}
		switch n.Op {
		case QueryOpFact:
			add(n.Text)
		case QueryOpCmp:
			if n.Cmp != nil {
				add(n.Cmp.Fact)
			}
			add(n.Text)
		default:
			for _, ch := range n.Children {
				visit(ch)
			}
		}
	}
	visit(a)
	return out
}

// ConditionBuildOptions configures conversion of a QueryAST into a Condition tree.
type ConditionBuildOptions struct {
	Model              string
	MinSimilarity      float64
	NegativeSimilarity float64
	TopK               int
	FactKeys           []string
	FactKeyPrefix      string
	ResolveCategory    bool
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
// positive/negative similarity thresholds, optional fact_key scoping, open-schema
// numeric comparison leaves, and optional categorical resolution.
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
				TargetKind:      "fact",
				Model:           opts.Model,
				Vector:          vec,
				FactKeys:        opts.FactKeys,
				FactKeyPrefix:   opts.FactKeyPrefix,
				MinSimilarity:   minSim,
				TopK:            opts.TopK,
				ResolveCategory: opts.ResolveCategory,
			},
		}, nil

	case QueryOpCmp:
		if a.Cmp == nil {
			return nil, fmt.Errorf("%w: cmp node missing comparison payload", ErrInvalidInput)
		}
		var factVec []float32
		if fact := strings.TrimSpace(a.Cmp.Fact); fact != "" {
			factVec = vectors[fact]
		}
		var fbVec []float32
		if txt := strings.TrimSpace(a.Text); txt != "" {
			fbVec = vectors[txt]
		}
		var valMax *float64
		if a.Cmp.ValueMax != nil {
			v := *a.Cmp.ValueMax
			valMax = &v
		}
		return &Condition{
			FactQuery:      strings.TrimSpace(a.Cmp.Fact),
			FactVector:     factVec,
			Op:             a.Cmp.Op,
			Value:          a.Cmp.Value,
			ValueMax:       valMax,
			Unit:           strings.TrimSpace(a.Cmp.Unit),
			FallbackText:   strings.TrimSpace(a.Text),
			FallbackVector: fbVec,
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
