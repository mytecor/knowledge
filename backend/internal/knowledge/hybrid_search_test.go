package knowledge

import (
	"context"
	"errors"
	"math"
	"sync/atomic"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

type spyGLiNER struct {
	calls atomic.Int32
	out   map[string]any
}

func (g *spyGLiNER) ExtractGLiNER(_ context.Context, _ string, _ map[string]any, _ float64, _, _ bool) (map[string]any, error) {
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
	valid := &ClientHints{
		VectorSpace: "embeddinggemma-2-3d",
		Spans: &ClientSpans{
			Items: []QuerySpan{
				{Kind: SpanKindWanted, Text: "balcony", Start: 0, End: 7},
			},
		},
		AST: &QueryAST{
			Op: QueryOpAnd,
			Children: []*QueryAST{
				{Op: QueryOpFact, Text: "balcony"},
				{Op: QueryOpNot, Children: []*QueryAST{{Op: QueryOpFact, Text: "stairs"}}},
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
			name: "span out of bounds",
			hints: &ClientHints{
				Spans: &ClientSpans{Items: []QuerySpan{{Kind: SpanKindWanted, Text: "x", Start: 0, End: 99}}},
			},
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
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := ValidateClientHints(tc.hints, "balcony", 3, "embeddinggemma-2-3d"); err == nil {
				t.Fatalf("expected validation error for %s", tc.name)
			}
		})
	}
}

func TestHybridResolve_Level1_ClientSpansSkipsServerGLiNER(t *testing.T) {
	gliner := &spyGLiNER{}
	emb := &spyEmbedder{dims: 3}
	svc := &Service{}
	svc.SetEmbeddingConfig("mock-emb", 3)
	svc.SetSearchPipeline(NewGLiNERQueryParser(gliner, 0.25), emb)

	query := "balcony and ac"
	hints := &ClientHints{
		Spans: &ClientSpans{
			Items: []QuerySpan{
				{Kind: SpanKindWantedCondition, Text: "balcony", Start: 0, End: 7},
				{Kind: SpanKindWantedCondition, Text: "ac", Start: 12, End: 14},
			},
		},
	}
	ast, vecs, trace, err := svc.resolveHybridNLQuery(context.Background(), query, hints)
	if err != nil {
		t.Fatalf("resolveHybridNLQuery failed: %v", err)
	}
	if gliner.calls.Load() != 0 {
		t.Fatalf("expected 0 server GLiNER calls, got %d", gliner.calls.Load())
	}
	if trace.GLiNER != "client" {
		t.Fatalf("expected gliner=client, got %q", trace.GLiNER)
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
	if trace.GLiNER != "disabled" || trace.Embeddings != "client" {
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
	if trace.GLiNER != "client" || trace.Embeddings != "mixed" {
		t.Fatalf("expected gliner=client embeddings=mixed, got %+v", trace)
	}
	if len(emb.inputs) != 1 || emb.inputs[0] != "pool" {
		t.Fatalf("expected server embedder to receive only missing leaf [pool], got %v", emb.inputs)
	}
	if vecs["balcony"][2] != 1 || len(vecs["pool"]) != 3 {
		t.Fatalf("unexpected vectors: %+v", vecs)
	}
}

func TestHybridResolve_Level0_GracefulFallbackWithoutGLiNER(t *testing.T) {
	emb := &spyEmbedder{dims: 3}
	svc := &Service{}
	svc.SetEmbeddingConfig("mock-emb", 3)
	svc.SetSearchPipeline(nil, emb)

	ast, vecs, trace, err := svc.resolveHybridNLQuery(context.Background(), "bright balcony", nil)
	if err != nil {
		t.Fatalf("resolveHybridNLQuery failed: %v", err)
	}
	if trace.GLiNER != "disabled" || trace.Embeddings != "server" {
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
