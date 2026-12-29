package knowledge_test

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

type fakeQueryLLM struct {
	calls    atomic.Int32
	lastReq  map[string]any
	resp     string
	respFunc func(req map[string]any) (string, error)
}

func (f *fakeQueryLLM) ChatCompletions(_ context.Context, req map[string]any) (string, error) {
	f.calls.Add(1)
	f.lastReq = req
	if f.respFunc != nil {
		return f.respFunc(req)
	}
	return f.resp, nil
}

func TestDecodeLLMQueryAST_FlatBooleanAndCmp(t *testing.T) {
	raw := `{
		"root": 0,
		"nodes": [
			{"id": 0, "op": "and", "children": [1, 2, 3, 4, 5]},
			{"id": 1, "op": "fact", "text": "балконом"},
			{"id": 2, "op": "or", "children": [6, 7]},
			{"id": 3, "op": "not", "children": [8]},
			{"id": 4, "op": "cmp", "text": "до 600 USD", "fact": "price", "cmp_op": "<=", "value": 600, "unit": "USD"},
			{"id": 5, "op": "cmp", "text": "от 50 до 80 м2", "fact": "area", "cmp_op": "between", "value": 80, "value_max": 50, "unit": "m2"},
			{"id": 6, "op": "fact", "text": "ванной"},
			{"id": 7, "op": "fact", "text": "душем"},
			{"id": 8, "op": "not", "children": [9]},
			{"id": 9, "op": "not", "children": [10]},
			{"id": 10, "op": "fact", "text": "лестницы"}
		]
	}`

	ast, err := knowledge.DecodeLLMQueryAST(raw, "fallback")
	if err != nil {
		t.Fatalf("DecodeLLMQueryAST error: %v", err)
	}
	if ast.Op != knowledge.QueryOpAnd || len(ast.Children) != 5 {
		b, _ := json.MarshalIndent(ast, "", "  ")
		t.Fatalf("expected top-level AND with 5 children, got:\n%s", string(b))
	}
	if ast.Children[0].Op != knowledge.QueryOpFact || ast.Children[0].Text != "балконом" {
		t.Fatalf("unexpected child 0: %+v", ast.Children[0])
	}
	if ast.Children[1].Op != knowledge.QueryOpOr || len(ast.Children[1].Children) != 2 {
		t.Fatalf("unexpected child 1: %+v", ast.Children[1])
	}
	// Triple negation NOT(NOT(NOT(лестницы))) collapses to NOT(лестницы).
	if ast.Children[2].Op != knowledge.QueryOpNot || len(ast.Children[2].Children) != 1 || ast.Children[2].Children[0].Text != "лестницы" {
		t.Fatalf("expected collapsed NOT(лестницы), got %+v", ast.Children[2])
	}
	// <= normalizes to lte.
	cmpPrice := ast.Children[3]
	if cmpPrice.Op != knowledge.QueryOpCmp || cmpPrice.Cmp == nil || cmpPrice.Cmp.Op != "lte" || cmpPrice.Cmp.Value != 600 || cmpPrice.Cmp.Unit != "USD" {
		t.Fatalf("unexpected price cmp: %+v", cmpPrice)
	}
	// Reversed between [80, 50] normalizes to [50, 80].
	cmpArea := ast.Children[4]
	if cmpArea.Op != knowledge.QueryOpCmp || cmpArea.Cmp == nil || cmpArea.Cmp.Op != "between" || cmpArea.Cmp.Value != 50 || cmpArea.Cmp.ValueMax == nil || *cmpArea.Cmp.ValueMax != 80 {
		t.Fatalf("unexpected area cmp: %+v", cmpArea)
	}

	leaves := ast.Leaves()
	// Should include fact leaves + cmp fact attributes + cmp fallback texts, deduplicated.
	wantContains := []string{"балконом", "ванной", "душем", "лестницы", "price", "до 600 USD", "area", "от 50 до 80 м2"}
	leafSet := make(map[string]bool, len(leaves))
	for _, l := range leaves {
		leafSet[l] = true
	}
	for _, w := range wantContains {
		if !leafSet[w] {
			t.Fatalf("expected leaf %q in %v", w, leaves)
		}
	}
}

func TestDecodeLLMQueryAST_RecursiveFallbackAndMarkdownFence(t *testing.T) {
	raw := "```json\n" + `{
		"op": "and",
		"children": [
			{"op": "fact", "text": "balcony"},
			{"op": "not", "children": [{"op": "fact", "text": "stairs"}]}
		]
	}` + "\n```"

	ast, err := knowledge.DecodeLLMQueryAST(raw, "balcony without stairs")
	if err != nil {
		t.Fatalf("DecodeLLMQueryAST error: %v", err)
	}
	if ast.Op != knowledge.QueryOpAnd || len(ast.Children) != 2 {
		t.Fatalf("expected AND(balcony, NOT(stairs)), got %+v", ast)
	}
	if ast.Children[1].Op != knowledge.QueryOpNot || ast.Children[1].Children[0].Text != "stairs" {
		t.Fatalf("expected NOT(stairs), got %+v", ast.Children[1])
	}
}

func TestDecodeLLMQueryAST_ValidationAndGracefulCmpFallback(t *testing.T) {
	// Cycle detection.
	cycle := `{"root":0,"nodes":[{"id":0,"op":"and","children":[1]},{"id":1,"op":"not","children":[0]}]}`
	if _, err := knowledge.DecodeLLMQueryAST(cycle, "x"); err == nil {
		t.Fatalf("expected error for cycle")
	}

	// Missing child ID.
	missing := `{"root":0,"nodes":[{"id":0,"op":"not","children":[99]}]}`
	if _, err := knowledge.DecodeLLMQueryAST(missing, "x"); err == nil {
		t.Fatalf("expected error for missing child id")
	}

	// Malformed cmp with text degrades gracefully to a fact leaf.
	malformedCmp := `{"root":0,"nodes":[{"id":0,"op":"cmp","text":"cheap price","fact":"price","cmp_op":"lte"}]}`
	ast, err := knowledge.DecodeLLMQueryAST(malformedCmp, "cheap price")
	if err != nil {
		t.Fatalf("expected graceful fallback to fact leaf, got error: %v", err)
	}
	if ast.Op != knowledge.QueryOpFact || ast.Text != "cheap price" {
		t.Fatalf("expected fact(cheap price), got %+v", ast)
	}
}

func TestLLMQueryParser_RequestPayloadAndLRUCache(t *testing.T) {
	llm := &fakeQueryLLM{
		resp: `{"root":0,"nodes":[{"id":0,"op":"fact","text":"rooftop pool"}]}`,
	}
	parser := knowledge.NewLLMQueryParser(llm, knowledge.LLMQueryParserConfig{
		Model:          "qwen3-8b",
		ResponseFormat: "json_schema",
		MaxTokens:      256,
	})

	ast1, err := parser.ParseQuery(context.Background(), "rooftop pool")
	if err != nil {
		t.Fatalf("ParseQuery 1: %v", err)
	}
	if ast1.Op != knowledge.QueryOpFact || ast1.Text != "rooftop pool" {
		t.Fatalf("unexpected AST: %+v", ast1)
	}
	if llm.lastReq["model"] != "qwen3-8b" {
		t.Fatalf("expected model=qwen3-8b, got %v", llm.lastReq["model"])
	}
	if llm.lastReq["max_tokens"] != 256 {
		t.Fatalf("expected max_tokens=256, got %v", llm.lastReq["max_tokens"])
	}
	rf, _ := llm.lastReq["response_format"].(map[string]any)
	if rf["type"] != "json_schema" {
		t.Fatalf("expected json_schema response_format, got %#v", rf)
	}

	// Second call must hit in-memory LRU cache (0 extra LLM calls).
	ast2, err := parser.ParseQuery(context.Background(), "  rooftop pool  ")
	if err != nil {
		t.Fatalf("ParseQuery 2: %v", err)
	}
	if ast2.Text != "rooftop pool" {
		t.Fatalf("unexpected cached AST: %+v", ast2)
	}
	if llm.calls.Load() != 1 {
		t.Fatalf("expected 1 LLM call due to LRU cache, got %d", llm.calls.Load())
	}

	// CacheKey must differ across models and queries.
	other := knowledge.NewLLMQueryParser(llm, knowledge.LLMQueryParserConfig{Model: "other-model"})
	if parser.CacheKey("rooftop pool") == other.CacheKey("rooftop pool") {
		t.Fatalf("expected distinct cache keys for different models")
	}
	if parser.CacheKey("rooftop pool") != parser.CacheKey("  rooftop pool ") {
		t.Fatalf("expected trimmed query to share cache key")
	}
}

type fakeQueryEmbedder struct {
	calls   atomic.Int32
	vectors map[string][]float32
}

func (f *fakeQueryEmbedder) CreateEmbeddings(_ context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error) {
	f.calls.Add(1)
	out := make([][]float32, len(req.Input))
	for i, text := range req.Input {
		if v, ok := f.vectors[text]; ok {
			out[i] = v
		} else {
			out[i] = makeUnitVec768(0)
		}
	}
	return out, nil
}

func makeUnitVec768(hotIdx int) []float32 {
	v := make([]float32, 768)
	v[hotIdx] = 1.0
	return v
}

func TestSearch_NaturalLanguagePipelineEndToEnd(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// Seed documents A, B, C, D, E, F matching the spec example:
	// Balcony: A, B, C, E
	// Bathtub: A, D, E
	// Shower:  B, C, F
	// Stairs:  C, E
	// Expected for "балконом И (ванной ИЛИ душем) И НЕ лестницы": A, B!
	const model = "embedding-gemma-test"
	svc.SetEmbeddingConfig(model, 768)

	vecBalcony := makeUnitVec768(1)
	vecBathtub := makeUnitVec768(2)
	vecShower := makeUnitVec768(3)
	vecStairs := makeUnitVec768(4)

	type docSeed struct {
		id     string
		source string
		facts  []struct {
			text string
			vec  []float32
		}
	}
	seeds := []docSeed{
		{id: "doc-A", source: "rentals", facts: []struct {
			text string
			vec  []float32
		}{{"The apartment has a private balcony.", vecBalcony}, {"There is a bathtub in the bathroom.", vecBathtub}}},
		{id: "doc-B", source: "rentals", facts: []struct {
			text string
			vec  []float32
		}{{"The apartment has a private balcony.", vecBalcony}, {"The bathroom has a walk-in shower.", vecShower}}},
		{id: "doc-C", source: "rentals", facts: []struct {
			text string
			vec  []float32
		}{{"The apartment has a private balcony.", vecBalcony}, {"The bathroom has a walk-in shower.", vecShower}, {"A staircase leads to the upper floor.", vecStairs}}},
		{id: "doc-D", source: "rentals", facts: []struct {
			text string
			vec  []float32
		}{{"There is a bathtub in the bathroom.", vecBathtub}}},
		{id: "doc-E", source: "rentals", facts: []struct {
			text string
			vec  []float32
		}{{"The apartment has a private balcony.", vecBalcony}, {"There is a bathtub in the bathroom.", vecBathtub}, {"A staircase leads to the upper floor.", vecStairs}}},
		{id: "doc-F", source: "rentals", facts: []struct {
			text string
			vec  []float32
		}{{"The bathroom has a walk-in shower.", vecShower}}},
		// Doc in another source/collection that should be excluded by Source="rentals"
		{id: "doc-other", source: "chats", facts: []struct {
			text string
			vec  []float32
		}{{"The apartment has a private balcony.", vecBalcony}, {"There is a bathtub in the bathroom.", vecBathtub}}},
	}

	for _, ds := range seeds {
		detFacts := make([]knowledge.FactInput, len(ds.facts))
		for i, f := range ds.facts {
			txt := f.text
			detFacts[i] = knowledge.FactInput{
				FactKey:   "feature",
				FactType:  knowledge.FactTypeStatement,
				Polarity:  knowledge.PolarityPositive,
				ValueText: &txt,
			}
		}
		if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:         ds.id,
			Source:             ds.source,
			SourceRevision:     "v1",
			DeterministicFacts: detFacts,
		}); err != nil {
			t.Fatalf("ingest %s: %v", ds.id, err)
		}
		snap, err := svc.GetDocument(ctx, ds.id, nil, false)
		if err != nil {
			t.Fatalf("get %s: %v", ds.id, err)
		}
		for _, fact := range snap.Facts {
			var vec []float32
			for _, f := range ds.facts {
				if fact.ValueText != nil && *fact.ValueText == f.text {
					vec = f.vec
					break
				}
			}
			fid := fact.ID
			if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
				TargetKind:     "fact",
				DocumentID:     ds.id,
				DocumentFactID: &fid,
				Model:          model,
				Vector:         vec,
			}); err != nil {
				t.Fatalf("upsert embedding for %s: %v", ds.id, err)
			}
		}
	}

	// Wire LLM query parser + batch leaf embedder.
	query := "Квартира с балконом и ванной или душем, но без лестницы."
	llm := &fakeQueryLLM{
		resp: `{
			"root": 0,
			"nodes": [
				{"id": 0, "op": "and", "children": [1, 2, 3]},
				{"id": 1, "op": "fact", "text": "балконом"},
				{"id": 2, "op": "or", "children": [4, 5]},
				{"id": 3, "op": "not", "children": [6]},
				{"id": 4, "op": "fact", "text": "ванной"},
				{"id": 5, "op": "fact", "text": "душем"},
				{"id": 6, "op": "fact", "text": "лестницы"}
			]
		}`,
	}
	embedder := &fakeQueryEmbedder{
		vectors: map[string][]float32{
			"балконом": vecBalcony,
			"ванной":   vecBathtub,
			"душем":    vecShower,
			"лестницы": vecStairs,
		},
	}
	svc.SetSearchPipeline(knowledge.NewLLMQueryParser(llm, knowledge.LLMQueryParserConfig{Model: "mock-llm"}), embedder)

	res, err := svc.Search(ctx, knowledge.SearchQuery{
		Query:         query,
		Source:        "rentals",
		MinSimilarity: 0.80,
	})
	if err != nil {
		t.Fatalf("Search error: %v", err)
	}
	if res.ParsedQuery == nil || res.ParsedQuery.Op != knowledge.QueryOpAnd {
		t.Fatalf("expected ParsedQuery AST in response, got %+v", res.ParsedQuery)
	}
	if res.Total != 2 || len(res.Hits) != 2 {
		t.Fatalf("expected exactly 2 hits (doc-A, doc-B), got total=%d hits=%+v", res.Total, res.Hits)
	}
	if res.Hits[0].DocumentID != "doc-A" || res.Hits[1].DocumentID != "doc-B" {
		t.Fatalf("expected [doc-A, doc-B], got [%s, %s]", res.Hits[0].DocumentID, res.Hits[1].DocumentID)
	}
	if embedder.calls.Load() != 1 {
		t.Fatalf("expected exactly 1 batch embedding call for all 4 leaves, got %d", embedder.calls.Load())
	}

	// Second identical search must hit query_parser_cache + query_embedding_cache (0 additional calls).
	res2, err := svc.Search(ctx, knowledge.SearchQuery{
		Query:         query,
		Source:        "rentals",
		MinSimilarity: 0.80,
	})
	if err != nil {
		t.Fatalf("second Search error: %v", err)
	}
	if res2.Total != 2 {
		t.Fatalf("expected 2 hits on cached search, got %d", res2.Total)
	}
	if llm.calls.Load() != 1 {
		t.Fatalf("expected cache hit (still 1 LLM call), got %d", llm.calls.Load())
	}
	if embedder.calls.Load() != 1 {
		t.Fatalf("expected cache hit (still 1 embedder call), got %d", embedder.calls.Load())
	}
}

func TestSearch_UniversalNLOpenNumericAndSemanticEndToEnd(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	const model = "embedding-gemma-test"
	svc.SetEmbeddingConfig(model, 768)

	vecElectric := makeUnitVec768(11)
	vecPrice := makeUnitVec768(12)
	vecMileage := makeUnitVec768(13)

	// Domain-agnostic car listings (proving zero apartments hardcoding in knowledge).
	type carSeed struct {
		id      string
		price   float64
		mileage float64
		fuel    string
		vec     []float32
	}
	cars := []carSeed{
		{id: "car-match", price: 22000, mileage: 35000, fuel: "electric motor", vec: vecElectric},
		{id: "car-too-expensive", price: 45000, mileage: 10000, fuel: "electric motor", vec: vecElectric},
		{id: "car-high-mileage", price: 18000, mileage: 120000, fuel: "electric motor", vec: vecElectric},
		{id: "car-gas", price: 19000, mileage: 25000, fuel: "gasoline engine", vec: makeUnitVec768(14)},
	}

	for _, c := range cars {
		price := c.price
		mileage := c.mileage
		usd := "USD"
		km := "km"
		fuelText := c.fuel
		if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     c.id,
			Source:         "cars",
			SourceRevision: "v1",
			DeterministicFacts: []knowledge.FactInput{
				{FactKey: "price", FactType: knowledge.FactTypeNumber, Polarity: knowledge.PolarityPositive, ValueNum: &price, ValueUnit: &usd},
				{FactKey: "mileage", FactType: knowledge.FactTypeNumber, Polarity: knowledge.PolarityPositive, ValueNum: &mileage, ValueUnit: &km},
				{FactKey: "drivetrain", FactType: knowledge.FactTypeStatement, Polarity: knowledge.PolarityPositive, ValueText: &fuelText},
			},
		}); err != nil {
			t.Fatalf("ingest %s: %v", c.id, err)
		}
		snap, err := svc.GetDocument(ctx, c.id, nil, false)
		if err != nil {
			t.Fatalf("get %s: %v", c.id, err)
		}
		for _, f := range snap.Facts {
			if f.FactKey == "drivetrain" {
				fid := f.ID
				if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
					TargetKind:     "fact",
					DocumentID:     c.id,
					DocumentFactID: &fid,
					Model:          model,
					Vector:         c.vec,
				}); err != nil {
					t.Fatalf("upsert embedding %s: %v", c.id, err)
				}
			}
		}
	}

	llm := &fakeQueryLLM{
		resp: `{
			"root": 0,
			"nodes": [
				{"id": 0, "op": "and", "children": [1, 2, 3]},
				{"id": 1, "op": "fact", "text": "electric"},
				{"id": 2, "op": "cmp", "text": "under 30000 USD", "fact": "price", "cmp_op": "lte", "value": 30000, "unit": "USD"},
				{"id": 3, "op": "cmp", "text": "under 50000 km", "fact": "mileage", "cmp_op": "lte", "value": 50000, "unit": "km"}
			]
		}`,
	}
	embedder := &fakeQueryEmbedder{
		vectors: map[string][]float32{
			"electric":        vecElectric,
			"price":           vecPrice,
			"price (USD)":     vecPrice,
			"mileage":         vecMileage,
			"mileage (km)":    vecMileage,
			"under 30000 USD": vecPrice,
			"under 50000 km":  vecMileage,
		},
	}
	svc.SetSearchPipeline(knowledge.NewLLMQueryParser(llm, knowledge.LLMQueryParserConfig{Model: "mock-llm"}), embedder)

	res, err := svc.Search(ctx, knowledge.SearchQuery{
		Query:         "electric car under 30000 USD and under 50000 km",
		Source:        "cars",
		MinSimilarity: 0.85,
	})
	if err != nil {
		t.Fatalf("Search error: %v", err)
	}
	if res.Total != 1 || len(res.Hits) != 1 || res.Hits[0].DocumentID != "car-match" {
		t.Fatalf("expected only [car-match], got total=%d hits=%+v", res.Total, res.Hits)
	}
	if res.PlanTrace == nil || res.PlanTrace.Parser != "server" {
		t.Fatalf("expected parser=server in PlanTrace, got %+v", res.PlanTrace)
	}
}

func TestSearch_ExactCandidateScopedNotAvoidsANNFalsePositives(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	const model = "exact-not-test"
	vecBalcony := makeUnitVec768(10)
	vecStairs := makeUnitVec768(20)

	// Create 5 documents with balcony; 4 of them ALSO have stairs.
	for i := 0; i < 5; i++ {
		docID := "doc-" + string(rune('1'+i))
		bText := "private balcony"
		facts := []knowledge.FactInput{{
			FactKey:   "feature",
			FactType:  knowledge.FactTypeStatement,
			Polarity:  knowledge.PolarityPositive,
			ValueText: &bText,
		}}
		if i > 0 {
			sText := "internal stairs"
			facts = append(facts, knowledge.FactInput{
				FactKey:   "feature",
				FactType:  knowledge.FactTypeStatement,
				Polarity:  knowledge.PolarityPositive,
				ValueText: &sText,
			})
		}
		if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:         docID,
			Source:             "rentals",
			SourceRevision:     "v1",
			DeterministicFacts: facts,
		}); err != nil {
			t.Fatalf("ingest %s: %v", docID, err)
		}
		snap, err := svc.GetDocument(ctx, docID, nil, false)
		if err != nil {
			t.Fatalf("get %s: %v", docID, err)
		}
		for _, f := range snap.Facts {
			fid := f.ID
			vec := vecBalcony
			if f.ValueText != nil && *f.ValueText == "internal stairs" {
				vec = vecStairs
			}
			if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
				TargetKind:     "fact",
				DocumentID:     docID,
				DocumentFactID: &fid,
				Model:          model,
				Vector:         vec,
			}); err != nil {
				t.Fatalf("upsert embedding %s: %v", docID, err)
			}
		}
	}

	// Deliberately set TopK=1 on the negated stairs predicate: a global ANN search
	// would miss 3 of the 4 stairs docs, but exact candidate-scoped NOT must exclude all 4.
	res, err := svc.Search(ctx, knowledge.SearchQuery{
		Source:  "rentals",
		NotMode: knowledge.NotModeExclude,
		Condition: &knowledge.Condition{
			And: []*knowledge.Condition{
				{Vector: &knowledge.VectorPredicate{TargetKind: "fact", Model: model, Vector: vecBalcony, MinSimilarity: 0.9, TopK: 10}},
				{Not: &knowledge.Condition{Vector: &knowledge.VectorPredicate{TargetKind: "fact", Model: model, Vector: vecStairs, MinSimilarity: 0.9, TopK: 1}}},
			},
		},
	})
	if err != nil {
		t.Fatalf("Search error: %v", err)
	}
	if res.Total != 1 || len(res.Hits) != 1 || res.Hits[0].DocumentID != "doc-1" {
		t.Fatalf("expected only [doc-1] (all 4 stairs docs excluded despite TopK=1), got total=%d hits=%+v", res.Total, res.Hits)
	}
}

// TestLLMQueryParserLive runs an opt-in live smoke test against an OpenAI-compatible
// LLM endpoint when RUN_LIVE_LLM_PARSER_TEST=1, LLM_BASE_URL, and SEARCH_LLM_MODEL/LLM_MODEL are set.
func TestLLMQueryParserLive(t *testing.T) {
	if os.Getenv("RUN_LIVE_LLM_PARSER_TEST") != "1" {
		t.Skip("set RUN_LIVE_LLM_PARSER_TEST=1 to run live LLM query parser smoke test")
	}
	baseURL := strings.TrimSpace(os.Getenv("LLM_BASE_URL"))
	apiKey := strings.TrimSpace(os.Getenv("LLM_API_KEY"))
	model := strings.TrimSpace(os.Getenv("SEARCH_LLM_MODEL"))
	if model == "" {
		model = strings.TrimSpace(os.Getenv("LLM_MODEL"))
	}
	if baseURL == "" || model == "" {
		t.Skip("LLM_BASE_URL and SEARCH_LLM_MODEL/LLM_MODEL are required for live test")
	}

	client := llmclient.NewClient(llmclient.Config{
		BaseURL: baseURL,
		APIKey:  apiKey,
		Model:   model,
	})
	parser := knowledge.NewLLMQueryParser(client, knowledge.LLMQueryParserConfig{Model: model})

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	for _, q := range []string{
		"Квартира с балконом и ванной или душем, но без лестницы, до 600 USD",
		"electric car under 30000 USD without accidents",
	} {
		ast, err := parser.ParseQuery(ctx, q)
		if err != nil {
			t.Fatalf("ParseQuery(%q) failed: %v", q, err)
		}
		b, _ := json.Marshal(ast)
		t.Logf("query=%q -> ast=%s", q, string(b))
	}
}
