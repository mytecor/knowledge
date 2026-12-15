package searchcore

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestHTTPClient_RoundTripAndAuth(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/v1/search":
			if r.Header.Get("Authorization") != "Bearer secret-key" {
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
			var q SearchQuery
			if err := json.NewDecoder(r.Body).Decode(&q); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			if q.ClientHints == nil || len(q.ClientHints.Vectors["balcony"]) != 3 {
				http.Error(w, "missing client_hints", http.StatusBadRequest)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(SearchResult{
				Total:     1,
				FullCount: 1,
				PlanTrace: &PlanTrace{GLiNER: "disabled", Embeddings: "client", PlanMs: 0.4, IndexMs: 12.1},
				Hits:      []SearchHit{{DocumentID: "doc-1", State: MatchMatched, Score: 0.91}},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	var backend Backend = NewHTTPClient(srv.URL, "secret-key", srv.Client())
	if err := backend.Ping(context.Background()); err != nil {
		t.Fatalf("Ping failed: %v", err)
	}
	res, err := backend.Search(context.Background(), SearchQuery{
		Query: "balcony",
		ClientHints: &ClientHints{
			Vectors: map[string][]float32{"balcony": {1, 0, 0}},
		},
	})
	if err != nil {
		t.Fatalf("Search failed: %v", err)
	}
	if res.Total != 1 || res.Hits[0].DocumentID != "doc-1" {
		t.Fatalf("unexpected result: %+v", res)
	}
	if res.PlanTrace == nil || res.PlanTrace.Embeddings != "client" {
		t.Fatalf("missing plan_trace: %+v", res.PlanTrace)
	}
}

func TestSearchOnlyHandler_BlocksWriteRoutes(t *testing.T) {
	eng := NewEngine(nil, Options{})
	h := eng.HTTPHandler()

	// Write endpoint must not be exposed in SearchOnly mode.
	req := httptest.NewRequest(http.MethodPost, "/v1/documents/doc-1/revisions", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusNotFound && rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("expected 404/405 for write endpoint in SearchOnly mode, got %d", rec.Code)
	}
}
