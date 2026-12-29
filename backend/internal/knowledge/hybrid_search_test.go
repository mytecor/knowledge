package knowledge

import (
	"context"
	"errors"
	"math"
	"sync/atomic"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

type spyLLM struct {
	calls atomic.Int32
	out   string
}

func (g *spyLLM) ChatCompletions(_ context.Context, _ map[string]any) (string, error) {
	g.calls.Add(1)
	return g.out, nil
}

type spyEmbedder struct {
	calls  atomic.Int32
	inputs []string
	dims   int
}

func (e *spyEmbedder) CreateEmbeddings(_ context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error) {
	e.calls.Add(1)
	e.inputs = append(e.inputs, req.Input...)
	dims := e.dims
	if dims <= 0 {
		dims = 3
	}
	out := make([][]float32, len(req.Input))
	for i := range req.Input {
		v := make([]float32, dims)
		v[i%dims] = 1
		out[i] = v
	}
	return out, nil
}

func unitVec(dims, idx int) []float32 {
	v := make([]float32, dims)
	v[idx%dims] = 1
	return v
}

func TestValidateClientHints(t *testing.T) {
	maxVal := 1000.0
	valid := &ClientHints{
		VectorSpace: "embeddinggemma-2-3d",
		AST: &QueryAST{
			Op: QueryOpAnd,
			Children: []*QueryAST{
				{Op: QueryOpFact, Text: "balcony"},
				{Op: QueryOpNot, Children: []*QueryAST{{Op: QueryOpFact, Text: "stairs"}}},
				{Op: QueryOpCmp, Text: "500 to 1000 USD", Cmp: &QueryComparison{Fact: "price", Op: "between", Value: 500, ValueMax: &maxVal, Unit: "USD"}},
			},
		},
		Vectors: map[string][]float32{
			"balcony": unitVec(3, 0),
		},
	}
	if err := ValidateClientHints(valid, "balcony without stairs", 3, "embeddinggemma-2-3d"); err != nil {
		t.Fatalf("expected valid hints, got %v", err)
	}

	cases := []struct {
		name  string
		hints *ClientHints
	}{
		{
			name:  "wrong vector space",
			hints: &ClientHints{VectorSpace: "other-space"},
		},
		{
			name:  "wrong dims",
			hints: &ClientHints{Vectors: map[string][]float32{"a": {1, 0}}},
		},
		{
			name:  "non-unit norm",
			hints: &ClientHints{Vectors: map[string][]float32{"a": {2, 0, 0}}},
		},
		{
			name:  "nan vector",
			hints: &ClientHints{Vectors: map[string][]float32{"a": {float32(math.NaN()), 0, 0}}},
		},
		{
			name: "invalid ast op",
			hints: &ClientHints{
				AST: &QueryAST{Op: "xor", Children: []*QueryAST{{Op: QueryOpFact, Text: "a"}}},
			},
		},
		{
			name: "and with 1 child",
			hints: &ClientHints{
				AST: &QueryAST{Op: QueryOpAnd, Children: []*QueryAST{{Op: QueryOpFact, Text: "a"}}},
			},
		},
		{
			name: "cmp missing payload",
			hints: &ClientHints{
				AST: &QueryAST{Op: QueryOpCmp, Text: "under 500"},
			},
		},
		{
			name: "cmp between missing value_max",
			hints: &ClientHints{
				AST: &QueryAST{Op: QueryOpCmp, Cmp: &QueryComparison{Op: "between", Value: 100}},
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := ValidateClientHints(tc.hints, "balcony", 3, "embeddinggemma-2-3d"); err == nil {
				t.Fatalf("expected validation error for %s", tc.name)
			}
		})
	}
}

func TestHybridResolve_Level1_ClientASTSkipsServerParser(t *testing.T) {
	llm := &spyLLM{out: `{"root":0,"nodes":[{"id":0,"op":"fact","text":"unused"}]}`}
	emb := &spyEmbedder{dims: 3}
	svc := &Service{}
	svc.SetEmbeddingConfig("mock-emb", 3)
	svc.SetSearchPipeline(NewLLMQueryParser(llm, LLMQueryParserConfig{Model: "mock-llm"}), emb)

	query := "balcony and ac"
	hints := &ClientHints{
		AST: &QueryAST{
			Op: QueryOpAnd,
			Children: []*QueryAST{
				{Op: QueryOpFact, Text: "balcony"},
				{Op: QueryOpFact, Text: "ac"},
			},
		},
	}
	ast, vecs, trace, err := svc.resolveHybridNLQuery(context.Background(), query, hints)
	if err != nil {
		t.Fatalf("resolveHybridNLQuery failed: %v", err)
	}
	if llm.calls.Load() != 0 {
		t.Fatalf("expected 0 server LLM calls, got %d", llm.calls.Load())
	}
	if trace.Parser != "client" {
		t.Fatalf("expected parser=client, got %q", trace.Parser)
	}
	if trace.Embeddings != "server" {
		t.Fatalf("expected embeddings=server, got %q", trace.Embeddings)
	}
	if ast.Op != QueryOpAnd || len(ast.Children) != 2 {
		t.Fatalf("unexpected AST: %+v", ast)
	}
	if len(vecs["balcony"]) != 3 || len(vecs["ac"]) != 3 {
		t.Fatalf("missing leaf vectors: %+v", vecs)
	}
}

func TestHybridResolve_Level2_EmbedderOnlyWithZeroServerML(t *testing.T) {
	// Zero server ML configured (both queryParser and queryEmbedder nil).
	svc := &Service{}
	svc.SetEmbeddingConfig("mock-emb", 3)

	clientVec := unitVec(3, 1)
	hints := &ClientHints{
		Vectors: map[string][]float32{"balcony": clientVec},
	}
	ast, vecs, trace, err := svc.resolveHybridNLQuery(context.Background(), "balcony", hints)
	if err != nil {
		t.Fatalf("resolveHybridNLQuery failed: %v", err)
	}
	if trace.Parser != "disabled" || trace.Embeddings != "client" {
		t.Fatalf("unexpected trace: %+v", trace)
	}
	if ast.Op != QueryOpFact || ast.Text != "balcony" {
		t.Fatalf("unexpected AST: %+v", ast)
	}
	if vecs["balcony"][1] != 1 {
		t.Fatalf("expected client vector to be reused, got %+v", vecs["balcony"])
	}
}

func TestHybridResolve_PartialClientVectorsOnlyEmbedsMissingLeaves(t *testing.T) {
	emb := &spyEmbedder{dims: 3}
	svc := &Service{}
	svc.SetEmbeddingConfig("mock-emb", 3)
	svc.SetSearchPipeline(nil, emb)

	hints := &ClientHints{
		AST: &QueryAST{
			Op: QueryOpAnd,
			Children: []*QueryAST{
				{Op: QueryOpFact, Text: "balcony"},
				{Op: QueryOpFact, Text: "pool"},
			},
		},
		Vectors: map[string][]float32{
			"balcony": unitVec(3, 2),
		},
	}
	_, vecs, trace, err := svc.resolveHybridNLQuery(context.Background(), "", hints)
	if err != nil {
		t.Fatalf("resolveHybridNLQuery failed: %v", err)
	}
	if trace.Parser != "client" || trace.Embeddings != "mixed" {
		t.Fatalf("expected parser=client embeddings=mixed, got %+v", trace)
	}
	if len(emb.inputs) != 1 || emb.inputs[0] != "pool" {
		t.Fatalf("expected server embedder to receive only missing leaf [pool], got %v", emb.inputs)
	}
	if vecs["balcony"][2] != 1 || len(vecs["pool"]) != 3 {
		t.Fatalf("unexpected vectors: %+v", vecs)
	}
}

func TestHybridResolve_Level0_GracefulFallbackWithoutParser(t *testing.T) {
	emb := &spyEmbedder{dims: 3}
	svc := &Service{}
	svc.SetEmbeddingConfig("mock-emb", 3)
	svc.SetSearchPipeline(nil, emb)

	ast, vecs, trace, err := svc.resolveHybridNLQuery(context.Background(), "bright balcony", nil)
	if err != nil {
		t.Fatalf("resolveHybridNLQuery failed: %v", err)
	}
	if trace.Parser != "disabled" || trace.Embeddings != "server" {
		t.Fatalf("unexpected trace: %+v", trace)
	}
	if ast.Op != QueryOpFact || ast.Text != "bright balcony" {
		t.Fatalf("unexpected AST: %+v", ast)
	}
	if len(vecs["bright balcony"]) != 3 {
		t.Fatalf("missing embedded query vector")
	}
}

func TestCompileQuery_CacheOnlyMissAndFullCompile(t *testing.T) {
	emb := &spyEmbedder{dims: 3}
	svc := &Service{}
	svc.SetEmbeddingConfig("mock-emb", 3)
	svc.SetVectorSpace("embeddinggemma-300m-3")
	svc.SetSearchPipeline(nil, emb)

	if _, err := svc.CompileQuery(context.Background(), CompileQueryOptions{
		Query:     "bright balcony",
		CacheOnly: true,
	}); !errors.Is(err, ErrCacheMiss) {
		t.Fatalf("expected ErrCacheMiss with CacheOnly=true and no pool, got %v", err)
	}

	compiled, err := svc.CompileQuery(context.Background(), CompileQueryOptions{
		Query:         "bright balcony",
		MinSimilarity: 0.72,
		FactKeyPrefix: "fact:",
	})
	if err != nil {
		t.Fatalf("CompileQuery failed: %v", err)
	}
	if compiled.Condition == nil || compiled.Condition.Vector == nil {
		t.Fatalf("expected vector condition, got %+v", compiled.Condition)
	}
	if compiled.Condition.Vector.FactKeyPrefix != "fact:" || compiled.Condition.Vector.MinSimilarity != 0.72 {
		t.Fatalf("unexpected vector predicate: %+v", compiled.Condition.Vector)
	}
	if len(compiled.Condition.Vector.Vector) != 3 {
		t.Fatalf("expected 3-d compiled vector, got %d", len(compiled.Condition.Vector.Vector))
	}
	if compiled.VectorSpace != "embeddinggemma-300m-3" {
		t.Fatalf("unexpected vector space %q", compiled.VectorSpace)
	}
}
