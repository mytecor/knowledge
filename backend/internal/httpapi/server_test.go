package httpapi_test

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"github.com/jackc/pgx/v5/pgxpool"

	"knowledge/backend/internal/httpapi"
	"knowledge/backend/internal/knowledge"
)

func TestHTTPAPI_EndToEnd(t *testing.T) {
	dbURL := os.Getenv("DATABASE_URL")
	if dbURL == "" {
		dbURL = "postgres://knowledge:knowledge@127.0.0.1:55433/knowledge?sslmode=disable"
	}
	ctx := context.Background()
	pool, err := pgxpool.New(ctx, dbURL)
	if err != nil {
		t.Skipf("skipping http integration test: %v", err)
	}
	if err := pool.Ping(ctx); err != nil {
		pool.Close()
		t.Skipf("skipping http integration test: %v", err)
	}
	defer pool.Close()

	_, err = pool.Exec(ctx, `
		TRUNCATE TABLE
			knowledge_events, extraction_jobs, embeddings, fact_evidences,
			document_facts, content_facts, extraction_profiles, revision_contents,
			contents, document_revisions, documents
		RESTART IDENTITY CASCADE
	`)
	if err != nil {
		t.Fatalf("truncate: %v", err)
	}

	srv := httptest.NewServer(httpapi.NewServer(knowledge.NewService(pool)))
	defer srv.Close()

	// 1. Health check
	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("healthz failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()

	// 2. Ingest revision
	ingestBody := `{
		"source": "demo",
		"source_revision": "r1",
		"contents": [{"kind": "text", "text_body": "2br flat"}],
		"deterministic_facts": [{"fact_key": "bedrooms", "fact_type": "number", "value_num": 2}]
	}`
	resp, err = http.Post(srv.URL+"/v1/documents/http-doc-1/revisions", "application/json", bytes.NewBufferString(ingestBody))
	if err != nil || resp.StatusCode != http.StatusCreated {
		t.Fatalf("ingest failed: status=%v err=%v", resp.StatusCode, err)
	}
	resp.Body.Close()

	// 3. Search
	searchBody := `{"condition": {"fact_key": "bedrooms", "op": "eq", "value": 2}}`
	resp, err = http.Post(srv.URL+"/v1/search", "application/json", bytes.NewBufferString(searchBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("search failed: status=%v err=%v", resp.StatusCode, err)
	}
	var sr knowledge.SearchResult
	if err := json.NewDecoder(resp.Body).Decode(&sr); err != nil {
		t.Fatalf("decode search: %v", err)
	}
	resp.Body.Close()
	if sr.Total != 1 || sr.Hits[0].DocumentID != "http-doc-1" {
		t.Fatalf("unexpected search result: %+v", sr)
	}

	// 4. Stateless cursor Event Stream
	resp, err = http.Get(srv.URL + "/v1/events?after=0&limit=10")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("events failed: status=%v err=%v", resp.StatusCode, err)
	}
	var ep knowledge.EventPage
	if err := json.NewDecoder(resp.Body).Decode(&ep); err != nil {
		t.Fatalf("decode events: %v", err)
	}
	resp.Body.Close()
	if len(ep.Events) != 1 || ep.NextCursor != ep.Events[0].Seq {
		t.Fatalf("unexpected event page: %+v", ep)
	}

	// 5. Upsert profile + explicit Backfill API
	profBody := `{"name":"llm_text","version":1,"content_kind":"text","active":true,"config":{"extractor":"llm","model":"gpt-4o-mini"}}`
	req, _ := http.NewRequest(http.MethodPut, srv.URL+"/v1/profiles", bytes.NewBufferString(profBody))
	req.Header.Set("Content-Type", "application/json")
	resp, err = http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("put profile failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()

	resp, err = http.Post(srv.URL+"/v1/profiles/llm_text/1/backfill", "application/json", nil)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("backfill failed: status=%v err=%v", resp.StatusCode, err)
	}
	var bfRes knowledge.BackfillProfileResult
	if err := json.NewDecoder(resp.Body).Decode(&bfRes); err != nil {
		t.Fatalf("decode backfill: %v", err)
	}
	resp.Body.Close()
	if bfRes.MatchedTargets != 1 || bfRes.EnqueuedCount != 1 {
		t.Fatalf("unexpected backfill result: %+v", bfRes)
	}

	// 6. Ops queue monitoring (GET /v1/jobs)
	resp, err = http.Get(srv.URL + "/v1/jobs?job_kind=extract_facts&status=pending&document_id=http-doc-1")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/jobs failed: status=%v err=%v", resp.StatusCode, err)
	}
	var jobsRes knowledge.JobListResult
	if err := json.NewDecoder(resp.Body).Decode(&jobsRes); err != nil {
		t.Fatalf("decode jobs: %v", err)
	}
	resp.Body.Close()
	if len(jobsRes.Jobs) != 1 || jobsRes.Jobs[0].JobKind != "extract_facts" || jobsRes.Jobs[0].ProfileName != "llm_text" || jobsRes.Counts["pending"] != 1 {
		t.Fatalf("unexpected jobs response: %+v", jobsRes)
	}
}
