package knowledge_test

import (
	"context"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
	"github.com/mytecor/knowledge/backend/pkg/searchcore"
)

type countingGLiNER struct {
	calls int
}

func (g *countingGLiNER) ExtractGLiNER(_ context.Context, _ string, _ map[string]any, _ float64, _, _ bool) (map[string]any, error) {
	g.calls++
	return map[string]any{"entities": map[string]any{}}, nil
}

type fixed768Embedder struct {
	calls   int
	vectors map[string][]float32
}

func (e *fixed768Embedder) CreateEmbeddings(_ context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error) {
	e.calls++
	out := make([][]float32, len(req.Input))
	for i, text := range req.Input {
		if v, ok := e.vectors[text]; ok {
			out[i] = v
		} else {
			out[i] = unitVec768(10+i, 1, -1, 0)
		}
	}
	return out, nil
}

func TestHybridSearch_PostgresIntegrationAndCacheIsolation(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	svc.SetEmbeddingConfig("mock-emb", 768)
	svc.SetVectorSpace("mock-space-768")

	balconyVec := unitVec768(0, 1, -1, 0)
	poolVec := unitVec768(1, 1, -1, 0)

	// Ingest two documents with facts and store fact embeddings.
	for _, d := range []struct {
		id   string
		fact string
		vec  []float32
	}{
		{"doc-balcony", "sunny balcony", balconyVec},
		{"doc-pool", "rooftop pool", poolVec},
	} {
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     d.id,
			Source:         "feed-a",
			SourceRevision: "r1",
			Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: d.fact}},
			DeterministicFacts: []knowledge.FactInput{
				{FactKey: "fact:feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr(d.fact)},
			},
		})
		if err != nil {
			t.Fatalf("ingest %s: %v", d.id, err)
		}
		snap, err := svc.GetDocument(ctx, d.id, nil, false)
		if err != nil || len(snap.Facts) == 0 {
			t.Fatalf("get doc %s: %v", d.id, err)
		}
		factID := snap.Facts[0].ID
		if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
			DocumentID:     d.id,
			DocumentFactID: &factID,
			Model:          "mock-emb",
			Vector:         d.vec,
		}); err != nil {
			t.Fatalf("upsert embedding %s: %v", d.id, err)
		}
	}

	// 1. Level 2 with ZERO server ML (both queryParser and queryEmbedder are nil):
	// Client supplies vectors["balcony"] -> finds doc-balcony and MUST NOT write into query_embedding_cache.
	res, err := svc.Search(ctx, knowledge.SearchQuery{
		Query:         "balcony",
		FactKeyPrefix: "fact:",
		MinSimilarity: 0.9,
		ClientHints: &knowledge.ClientHints{
			VectorSpace: "mock-space-768",
			Vectors:     map[string][]float32{"balcony": balconyVec},
		},
	})
	if err != nil {
		t.Fatalf("Level 2 search failed: %v", err)
	}
	if res.Total != 1 || res.Hits[0].DocumentID != "doc-balcony" {
		t.Fatalf("expected [doc-balcony], got %+v", res.Hits)
	}
	if res.PlanTrace == nil || res.PlanTrace.GLiNER != "disabled" || res.PlanTrace.Embeddings != "client" {
		t.Fatalf("unexpected plan_trace: %+v", res.PlanTrace)
	}

	// Verify cache-poisoning isolation: untrusted client vector must NOT be persisted.
	var cachedCount int
	if err := pool.QueryRow(ctx, `SELECT count(*) FROM query_embedding_cache WHERE query_text = 'balcony'`).Scan(&cachedCount); err != nil {
		t.Fatalf("query_embedding_cache check: %v", err)
	}
	if cachedCount != 0 {
		t.Fatalf("client-supplied vector polluted query_embedding_cache (%d rows)", cachedCount)
	}

	// 2. Level 1 (GLiNER-only on client) via public pkg/searchcore.NewEngine:
	// Server GLiNER is wired but MUST NOT be called; server embedder runs only for "pool".
	gliner := &countingGLiNER{}
	emb := &fixed768Embedder{vectors: map[string][]float32{"pool": poolVec}}
	eng := searchcore.NewEngine(pool, searchcore.Options{
		EmbeddingModel: "mock-emb",
		EmbeddingDims:  768,
		VectorSpace:    "mock-space-768",
		GLiNER:         gliner,
		Embedder:       emb,
	})
	res2, err := eng.Search(ctx, searchcore.SearchQuery{
		Query:         "pool",
		FactKeyPrefix: "fact:",
		MinSimilarity: 0.9,
		ClientHints: &searchcore.ClientHints{
			Spans: &searchcore.ClientSpans{
				Items: []searchcore.QuerySpan{
					{Kind: knowledge.SpanKindWanted, Text: "pool", Start: 0, End: 4},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("Level 1 searchcore.Engine search failed: %v", err)
	}
	if gliner.calls != 0 {
		t.Fatalf("expected 0 server GLiNER calls, got %d", gliner.calls)
	}
	if res2.Total != 1 || res2.Hits[0].DocumentID != "doc-pool" {
		t.Fatalf("expected [doc-pool], got %+v", res2.Hits)
	}
	if res2.PlanTrace == nil || res2.PlanTrace.GLiNER != "client" || res2.PlanTrace.Embeddings != "server" {
		t.Fatalf("unexpected plan_trace: %+v", res2.PlanTrace)
	}

	// Server-embedded "pool" SHOULD be persisted in query_embedding_cache.
	if err := pool.QueryRow(ctx, `SELECT count(*) FROM query_embedding_cache WHERE query_text = 'pool'`).Scan(&cachedCount); err != nil {
		t.Fatalf("query_embedding_cache check for pool: %v", err)
	}
	if cachedCount != 1 {
		t.Fatalf("expected server-computed vector for 'pool' to be cached, got %d rows", cachedCount)
	}
}
