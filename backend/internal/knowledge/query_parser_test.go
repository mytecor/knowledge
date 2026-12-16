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

type fakeGLiNER struct {
	resp map[string]any
}

func (f fakeGLiNER) ExtractGLiNER(_ context.Context, _ string, _ map[string]any, _ float64, _, _ bool) (map[string]any, error) {
	return f.resp, nil
}

func TestBuildQueryAST_SpecExampleNestedGroups(t *testing.T) {
	query := "Квартира с балконом и ванной или душем, но без лестницы."
	// Rune positions in query:
	// "балконом" -> [11, 19)
	// "ванной или душем" -> [22, 38)
	// "ванной" -> [22, 28)
	// "душем" -> [33, 38)
	// "балконом и ванной или душем" -> [11, 38)
	// "без лестницы" -> [43, 55)
	// "лестницы" -> [47, 55)
	spans := []knowledge.QuerySpan{
		{Kind: knowledge.SpanKindAndGroup, Text: "балконом и ванной или душем", Start: 11, End: 38, Confidence: 0.90},
		{Kind: knowledge.SpanKindFact, Text: "балконом", Start: 11, End: 19, Confidence: 0.95},
		{Kind: knowledge.SpanKindOrGroup, Text: "ванной или душем", Start: 22, End: 38, Confidence: 0.91},
		{Kind: knowledge.SpanKindFact, Text: "ванной", Start: 22, End: 28, Confidence: 0.94},
		{Kind: knowledge.SpanKindFact, Text: "душем", Start: 33, End: 38, Confidence: 0.93},
		{Kind: knowledge.SpanKindNotGroup, Text: "без лестницы", Start: 43, End: 55, Confidence: 0.96},
		{Kind: knowledge.SpanKindFact, Text: "лестницы", Start: 47, End: 55, Confidence: 0.92},
	}

	ast, err := knowledge.BuildQueryAST(query, spans)
	if err != nil {
		t.Fatalf("BuildQueryAST error: %v", err)
	}

	if ast.Op != knowledge.QueryOpAnd || len(ast.Children) != 3 {
		b, _ := json.MarshalIndent(ast, "", "  ")
		t.Fatalf("expected top-level AND with 3 children (balcony, OR(bathtub,shower), NOT(stairs)), got:\n%s", string(b))
	}
	if ast.Children[0].Op != knowledge.QueryOpFact || ast.Children[0].Text != "балконом" {
		t.Fatalf("expected child 0 = fact(балконом), got %+v", ast.Children[0])
	}
	if ast.Children[1].Op != knowledge.QueryOpOr || len(ast.Children[1].Children) != 2 {
		t.Fatalf("expected child 1 = OR(ванной, душем), got %+v", ast.Children[1])
	}
	if ast.Children[1].Children[0].Text != "ванной" || ast.Children[1].Children[1].Text != "душем" {
		t.Fatalf("unexpected OR children: %+v", ast.Children[1].Children)
	}
	if ast.Children[2].Op != knowledge.QueryOpNot || len(ast.Children[2].Children) != 1 || ast.Children[2].Children[0].Text != "лестницы" {
		t.Fatalf("expected child 2 = NOT(лестницы), got %+v", ast.Children[2])
	}

	leaves := ast.Leaves()
	if len(leaves) != 4 || leaves[0] != "балконом" || leaves[1] != "ванной" || leaves[2] != "душем" || leaves[3] != "лестницы" {
		t.Fatalf("unexpected leaves: %v", leaves)
	}
}

func TestBuildQueryAST_BareNotGroupCreatesLeaf(t *testing.T) {
	query := "Apartment with balcony, without stairs"
	spans := []knowledge.QuerySpan{
		{Kind: knowledge.SpanKindFact, Text: "balcony", Start: 15, End: 22, Confidence: 0.9},
		{Kind: knowledge.SpanKindNotGroup, Text: "stairs", Start: 32, End: 38, Confidence: 0.88},
	}

	ast, err := knowledge.BuildQueryAST(query, spans)
	if err != nil {
		t.Fatalf("BuildQueryAST error: %v", err)
	}
	if ast.Op != knowledge.QueryOpAnd || len(ast.Children) != 2 {
		t.Fatalf("expected AND(balcony, NOT(stairs)), got %+v", ast)
	}
	notNode := ast.Children[1]
	if notNode.Op != knowledge.QueryOpNot || len(notNode.Children) != 1 || notNode.Children[0].Text != "stairs" {
		t.Fatalf("expected NOT(stairs), got %+v", notNode)
	}
}

func TestBuildQueryAST_EmptySpansFallbackToSingleFact(t *testing.T) {
	ast, err := knowledge.BuildQueryAST("бассейн", nil)
	if err != nil {
		t.Fatalf("BuildQueryAST error: %v", err)
	}
	if ast.Op != knowledge.QueryOpFact || ast.Text != "бассейн" {
		t.Fatalf("expected single fact fallback, got %+v", ast)
	}
}

func TestExtractQuerySpans_UnicodeRuneOffsets(t *testing.T) {
	query := "Квартира с балконом, но без лестницы"
	raw := map[string]any{
		"entities": map[string]any{
			"fact": []any{
				map[string]any{"text": "балконом", "start": float64(11), "end": float64(19), "confidence": 0.95},
				map[string]any{"text": "лестницы", "start": float64(28), "end": float64(36), "confidence": 0.91},
			},
			"not_group": []any{
				map[string]any{"text": "без лестницы", "start": float64(24), "end": float64(36), "confidence": 0.93},
			},
		},
	}

	spans := knowledge.ExtractQuerySpans(query, raw)
	ast, err := knowledge.BuildQueryAST(query, spans)
	if err != nil {
		t.Fatalf("BuildQueryAST error: %v", err)
	}
	if ast.Op != knowledge.QueryOpAnd || len(ast.Children) != 2 {
		t.Fatalf("expected AND(балконом, NOT(лестницы)), got %+v", ast)
	}
	if ast.Children[1].Op != knowledge.QueryOpNot || ast.Children[1].Children[0].Text != "лестницы" {
		t.Fatalf("expected NOT(лестницы), got %+v", ast.Children[1])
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

	// Wire GLiNER query parser + batch leaf embedder.
	query := "Квартира с балконом и ванной или душем, но без лестницы."
	gliner := fakeGLiNER{
		resp: map[string]any{
			"entities": map[string]any{
				"and_group": []any{map[string]any{"text": "балконом и ванной или душем", "start": 11, "end": 38, "confidence": 0.90}},
				"fact": []any{
					map[string]any{"text": "балконом", "start": 11, "end": 19, "confidence": 0.95},
					map[string]any{"text": "ванной", "start": 22, "end": 28, "confidence": 0.94},
					map[string]any{"text": "душем", "start": 33, "end": 38, "confidence": 0.93},
					map[string]any{"text": "лестницы", "start": 47, "end": 55, "confidence": 0.92},
				},
				"or_group":  []any{map[string]any{"text": "ванной или душем", "start": 22, "end": 38, "confidence": 0.91}},
				"not_group": []any{map[string]any{"text": "без лестницы", "start": 43, "end": 55, "confidence": 0.96}},
			},
		},
	}
	embedder := &fakeQueryEmbedder{
		vectors: map[string][]float32{
			"балконом": vecBalcony,
			"ванной":   vecBathtub,
			"душем":    vecShower,
			"лестницы": vecStairs,
		},
	}
	svc.SetSearchPipeline(knowledge.NewGLiNERQueryParser(gliner, 0.35), embedder)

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

	// Second identical search must hit query_embedding_cache (0 additional embedder calls).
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
	if embedder.calls.Load() != 1 {
		t.Fatalf("expected cache hit (still 1 embedder call), got %d", embedder.calls.Load())
	}
}

func TestBuildQueryAST_PolaritySpansZeroDictionary(t *testing.T) {
	query := "Квартира с балконом и ванной или душем, но без лестницы."
	spans := []knowledge.QuerySpan{
		{Kind: knowledge.SpanKindWanted, Text: "балконом", Start: 11, End: 19, Confidence: 0.98},
		{Kind: knowledge.SpanKindWanted, Text: "ванной", Start: 22, End: 28, Confidence: 0.97},
		{Kind: knowledge.SpanKindWanted, Text: "душем", Start: 33, End: 38, Confidence: 0.97},
		{Kind: knowledge.SpanKindAlternative, Text: "ванной", Start: 22, End: 28, Confidence: 0.75},
		{Kind: knowledge.SpanKindAlternative, Text: "душем", Start: 33, End: 38, Confidence: 0.78},
		{Kind: knowledge.SpanKindExcluded, Text: "лестницы", Start: 47, End: 55, Confidence: 0.98},
	}

	ast, err := knowledge.BuildQueryAST(query, spans)
	if err != nil {
		t.Fatalf("BuildQueryAST error: %v", err)
	}
	if ast.Op != knowledge.QueryOpAnd || len(ast.Children) != 3 {
		b, _ := json.MarshalIndent(ast, "", "  ")
		t.Fatalf("expected AND(балконом, OR(ванной, душем), NOT(лестницы)), got:\n%s", string(b))
	}
	if ast.Children[0].Text != "балконом" {
		t.Fatalf("expected child 0 = балконом, got %+v", ast.Children[0])
	}
	if ast.Children[1].Op != knowledge.QueryOpOr || len(ast.Children[1].Children) != 2 {
		t.Fatalf("expected child 1 = OR(ванной, душем), got %+v", ast.Children[1])
	}
	if ast.Children[2].Op != knowledge.QueryOpNot || ast.Children[2].Children[0].Text != "лестницы" {
		t.Fatalf("expected child 2 = NOT(лестницы), got %+v", ast.Children[2])
	}

	// Overlapping alternative ("без лестницы") + excluded ("лестницы") promotes NOT("лестницы")
	// into OR("Холодильник", NOT("лестницы")).
	qOverlap := "Холодильник или без лестницы"
	astOverlap, err := knowledge.BuildQueryAST(qOverlap, []knowledge.QuerySpan{
		{Kind: knowledge.SpanKindWanted, Text: "Холодильник", Start: 0, End: 11, Confidence: 0.99},
		{Kind: knowledge.SpanKindAlternative, Text: "без лестницы", Start: 16, End: 28, Confidence: 0.52},
		{Kind: knowledge.SpanKindExcluded, Text: "лестницы", Start: 20, End: 28, Confidence: 0.52},
	})
	if err != nil {
		t.Fatalf("BuildQueryAST overlap error: %v", err)
	}
	if astOverlap.Op != knowledge.QueryOpOr || len(astOverlap.Children) != 2 ||
		astOverlap.Children[0].Text != "Холодильник" ||
		astOverlap.Children[1].Op != knowledge.QueryOpNot ||
		astOverlap.Children[1].Children[0].Text != "лестницы" {
		b, _ := json.MarshalIndent(astOverlap, "", "  ")
		t.Fatalf("expected OR(Холодильник, NOT(лестницы)), got:\n%s", string(b))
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

// TestGLiNERQueryParserLive runs an opt-in live smoke test against GLiNER2.5 Multi
// when LLM_BASE_URL and LLM_API_KEY are set in the environment.
func TestGLiNERQueryParserLive(t *testing.T) {
	baseURL := strings.TrimSpace(os.Getenv("LLM_BASE_URL"))
	apiKey := strings.TrimSpace(os.Getenv("LLM_API_KEY"))
	if baseURL == "" || apiKey == "" {
		t.Skip("set LLM_BASE_URL and LLM_API_KEY to run live GLiNER2.5 query parser test")
	}
	model := strings.TrimSpace(os.Getenv("SEARCH_GLINER_MODEL"))
	if model == "" {
		model = strings.TrimSpace(os.Getenv("LLM_MODEL"))
	}
	if model == "" {
		model = "gliner"
	}

	client := llmclient.NewClient(llmclient.Config{
		BaseURL: baseURL,
		APIKey:  apiKey,
		Model:   model,
	})
	parser := knowledge.NewGLiNERQueryParser(client, 0.25)
	if embModel := strings.TrimSpace(os.Getenv("EMBEDDING_MODEL")); embModel != "" {
		parser.SetOperatorClassifier(knowledge.NewSemanticOperatorClassifier(client, embModel, 768))
	}

	queries := []string{
		"Квартира с балконом и ванной или душем, но без лестницы.",
		"Холодильник и кондиционер, без лестницы",
		"Холодильник и (кондиционер или вентилятор), без внутренней лестницы",
		"Fridge or air conditioner, without stairs",
		"Лестница на второй этаж",
		"Без лестницы",
		"Не (холодильник и кондиционер)",
		"Не (холодильник или кондиционер)",
		"Холодильник или без лестницы",
		"NOT (NOT fridge)",
		"Căn hộ có ban công và máy giặt, không có cầu thang",
		// Deep 4-level recursion + other domains (chats, code, products)
		"балкон и (ванна или (душ и не (лестница или шум)))",
		"Сообщения от Алексея про деплой или релиз, без ошибок базы",
		"Go functions handling JWT auth or OAuth, without deprecated middleware",
		"Ноутбук с экраном OLED и 32 ГБ памяти, без Windows",
	}

	for _, q := range queries {
		t0 := time.Now()
		ast, err := parser.ParseQuery(context.Background(), q)
		if err != nil {
			t.Fatalf("ParseQuery(%q) failed: %v", q, err)
		}
		elapsed := time.Since(t0)
		t.Logf("[%dms] %s => %s | leaves=%v", elapsed.Milliseconds(), q, formatASTCompact(ast), ast.Leaves())
	}

	// Verify cached repeat call is sub-millisecond.
	t0 := time.Now()
	_, err := parser.ParseQuery(context.Background(), queries[0])
	if err != nil {
		t.Fatalf("cached ParseQuery failed: %v", err)
	}
	t.Logf("[cache hit: %s] %s", time.Since(t0), queries[0])
}

func formatASTCompact(n *knowledge.QueryAST) string {
	if n == nil {
		return "<nil>"
	}
	if n.Op == knowledge.QueryOpFact {
		return `"` + n.Text + `"`
	}
	parts := make([]string, len(n.Children))
	for i, ch := range n.Children {
		parts[i] = formatASTCompact(ch)
	}
	return strings.ToUpper(string(n.Op)) + "(" + strings.Join(parts, ", ") + ")"
}
