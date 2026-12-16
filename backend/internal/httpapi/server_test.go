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

	"github.com/mytecor/knowledge/backend/internal/httpapi"
	"github.com/mytecor/knowledge/backend/internal/knowledge"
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
			fact_embedding_cache, query_parser_cache, query_embedding_cache, knowledge_events, extraction_jobs, embeddings, document_fact_suppressions, fact_evidences,
			document_facts, content_facts, content_extractions, extraction_profiles, revision_contents,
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

func TestHTTPAPI_FactOnlyEmbeddingsAndOpsManagement(t *testing.T) {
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
			fact_embedding_cache, query_parser_cache, query_embedding_cache, knowledge_events, extraction_batch_items, extraction_batches, extraction_jobs,
			embeddings, document_fact_suppressions, fact_evidences, document_facts, content_facts, content_extractions,
			extraction_profiles, revision_contents, contents, document_revisions, documents
		RESTART IDENTITY CASCADE
	`)
	if err != nil {
		t.Fatalf("truncate: %v", err)
	}

	svc := knowledge.NewService(pool)
	srv := httptest.NewServer(httpapi.NewServer(svc))
	defer srv.Close()

	// Seed profile + 2 documents so pending extraction jobs are created.
	profBody := `{"name":"llm_text","version":1,"content_kind":"text","active":true,"config":{"extractor":"llm","model":"gpt-4o-mini"}}`
	req, _ := http.NewRequest(http.MethodPut, srv.URL+"/v1/profiles", bytes.NewBufferString(profBody))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("put profile failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()

	for _, docID := range []string{"ops-doc-1", "ops-doc-2"} {
		body := `{"source":"ops","source_revision":"r1","contents":[{"kind":"text","text_body":"text for ` + docID + `"}],"deterministic_facts":[{"fact_key":"summary","fact_type":"statement","value_text":"balcony view"}]}`
		resp, err = http.Post(srv.URL+"/v1/documents/"+docID+"/revisions", "application/json", bytes.NewBufferString(body))
		if err != nil || resp.StatusCode != http.StatusCreated {
			t.Fatalf("ingest %s failed: resp=%v err=%v", docID, resp, err)
		}
		resp.Body.Close()
	}

	// 1. Fact-only embeddings: reject content_text and content_image in POST /v1/embeddings and POST /v1/search.
	for _, badKind := range []string{"content_text", "content_image"} {
		badEmb := `{"target_kind":"` + badKind + `","content_hash":"abc","model":"test-embed","vector":[1,0,0]}`
		resp, err = http.Post(srv.URL+"/v1/embeddings", "application/json", bytes.NewBufferString(badEmb))
		if err != nil || resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("expected 400 for embedding target_kind=%s, got status=%v err=%v", badKind, resp.StatusCode, err)
		}
		resp.Body.Close()

		badSearch := `{"condition":{"vector":{"target_kind":"` + badKind + `","model":"test-embed","vector":[1,0,0]}}}`
		resp, err = http.Post(srv.URL+"/v1/search", "application/json", bytes.NewBufferString(badSearch))
		if err != nil || resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("expected 400 for search vector target_kind=%s, got status=%v err=%v", badKind, resp.StatusCode, err)
		}
		resp.Body.Close()
	}

	// Omitted target_kind defaults to "fact" and succeeds for a real document fact.
	snap, err := svc.GetDocument(ctx, "ops-doc-1", nil, false)
	if err != nil || len(snap.Facts) != 1 {
		t.Fatalf("get ops-doc-1: snap=%+v err=%v", snap, err)
	}
	factEmbReq, _ := json.Marshal(map[string]any{
		"document_id":      "ops-doc-1",
		"document_fact_id": snap.Facts[0].ID,
		"model":            "test-embed",
		"vector":           []float32{1, 0, 0},
	})
	resp, err = http.Post(srv.URL+"/v1/embeddings", "application/json", bytes.NewReader(factEmbReq))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("fact embedding without target_kind failed: status=%v err=%v", resp.StatusCode, err)
	}
	resp.Body.Close()

	// 2. Single job inspection, cancel, conflict, retry.
	jobsRes, err := svc.ListJobs(ctx, knowledge.ListJobsFilter{ProfileName: "llm_text"})
	if err != nil || len(jobsRes.Jobs) != 2 {
		t.Fatalf("expected 2 jobs, got %+v err=%v", jobsRes, err)
	}
	job1 := jobsRes.Jobs[1] // ops-doc-1
	job2 := jobsRes.Jobs[0] // ops-doc-2

	// GET /v1/jobs/{id}
	resp, err = http.Get(srv.URL + "/v1/jobs/" + jsonNumber(job1.ID))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/jobs/{id} failed: status=%v err=%v", resp.StatusCode, err)
	}
	var gotJob knowledge.JobView
	if err := json.NewDecoder(resp.Body).Decode(&gotJob); err != nil {
		t.Fatalf("decode job: %v", err)
	}
	resp.Body.Close()
	if gotJob.ID != job1.ID || gotJob.Status != "pending" {
		t.Fatalf("unexpected job: %+v", gotJob)
	}

	// GET nonexistent job -> 404
	resp, err = http.Get(srv.URL + "/v1/jobs/999999")
	if err != nil || resp.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 for nonexistent job, got status=%v err=%v", resp.StatusCode, err)
	}
	resp.Body.Close()

	// POST /v1/jobs/{id}/retry on pending job -> 409 Conflict
	resp, err = http.Post(srv.URL+"/v1/jobs/"+jsonNumber(job1.ID)+"/retry", "application/json", nil)
	if err != nil || resp.StatusCode != http.StatusConflict {
		t.Fatalf("expected 409 retrying pending job, got status=%v err=%v", resp.StatusCode, err)
	}
	resp.Body.Close()

	// POST /v1/jobs/{id}/cancel on pending job -> 200 OK
	resp, err = http.Post(srv.URL+"/v1/jobs/"+jsonNumber(job1.ID)+"/cancel", "application/json", bytes.NewBufferString(`{"reason":"pause profile"}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("cancel job1 failed: status=%v err=%v", resp.StatusCode, err)
	}
	var cancelledJob knowledge.JobView
	if err := json.NewDecoder(resp.Body).Decode(&cancelledJob); err != nil {
		t.Fatalf("decode cancelled job: %v", err)
	}
	resp.Body.Close()
	if cancelledJob.Status != "cancelled" || cancelledJob.LastError == nil || *cancelledJob.LastError != "pause profile" {
		t.Fatalf("unexpected cancelled job: %+v", cancelledJob)
	}

	// Cancelling already-cancelled job -> 409 Conflict
	resp, err = http.Post(srv.URL+"/v1/jobs/"+jsonNumber(job1.ID)+"/cancel", "application/json", nil)
	if err != nil || resp.StatusCode != http.StatusConflict {
		t.Fatalf("expected 409 cancelling cancelled job, got status=%v err=%v", resp.StatusCode, err)
	}
	resp.Body.Close()

	// Retry cancelled job -> 200 OK back to pending
	resp, err = http.Post(srv.URL+"/v1/jobs/"+jsonNumber(job1.ID)+"/retry", "application/json", nil)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("retry cancelled job1 failed: status=%v err=%v", resp.StatusCode, err)
	}
	var retriedJob knowledge.JobView
	if err := json.NewDecoder(resp.Body).Decode(&retriedJob); err != nil {
		t.Fatalf("decode retried job: %v", err)
	}
	resp.Body.Close()
	if retriedJob.Status != "pending" || retriedJob.Attempts != 0 || retriedJob.LastError != nil {
		t.Fatalf("unexpected retried job: %+v", retriedJob)
	}

	// 3. Bulk cancel and bulk retry (with dedupe conflict protection).
	resp, err = http.Post(srv.URL+"/v1/jobs/cancel", "application/json", bytes.NewBufferString(`{"profile_name":"llm_text","reason":"maintenance"}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("bulk cancel failed: status=%v err=%v", resp.StatusCode, err)
	}
	var bulkCancelRes knowledge.CancelJobsResult
	if err := json.NewDecoder(resp.Body).Decode(&bulkCancelRes); err != nil {
		t.Fatalf("decode bulk cancel: %v", err)
	}
	resp.Body.Close()
	if bulkCancelRes.CancelledCount != 2 || len(bulkCancelRes.JobIDs) != 2 {
		t.Fatalf("unexpected bulk cancel result: %+v", bulkCancelRes)
	}

	// Mark job2 as failed with attempts=5 and also create an active duplicate for job1's dedupe_key.
	if _, err := pool.Exec(ctx, `UPDATE extraction_jobs SET status = 'failed', attempts = 5, last_error = 'boom' WHERE id = $1`, job2.ID); err != nil {
		t.Fatalf("mark job2 failed: %v", err)
	}
	if _, err := pool.Exec(ctx, `
		INSERT INTO extraction_jobs (job_kind, content_hash, document_id, revision_id, profile_name, profile_version, dedupe_key, status)
		SELECT job_kind, content_hash, document_id, revision_id, profile_name, profile_version, dedupe_key, 'pending'
		FROM extraction_jobs WHERE id = $1
	`, job1.ID); err != nil {
		t.Fatalf("insert duplicate active job: %v", err)
	}

	// Retrying job1 directly should return 409 because an active job with the same dedupe_key exists.
	resp, err = http.Post(srv.URL+"/v1/jobs/"+jsonNumber(job1.ID)+"/retry", "application/json", nil)
	if err != nil || resp.StatusCode != http.StatusConflict {
		t.Fatalf("expected 409 for duplicate dedupe_key retry, got status=%v err=%v", resp.StatusCode, err)
	}
	resp.Body.Close()

	// Bulk retry cancelled jobs skips job1 cleanly (active duplicate exists).
	resp, err = http.Post(srv.URL+"/v1/jobs/retry", "application/json", bytes.NewBufferString(`{"status":"cancelled"}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("bulk retry cancelled failed: status=%v err=%v", resp.StatusCode, err)
	}
	var bulkRetryCancelled knowledge.RetryJobsResult
	if err := json.NewDecoder(resp.Body).Decode(&bulkRetryCancelled); err != nil {
		t.Fatalf("decode bulk retry cancelled: %v", err)
	}
	resp.Body.Close()
	if bulkRetryCancelled.RetriedCount != 0 {
		t.Fatalf("expected 0 retried due to active duplicate, got %+v", bulkRetryCancelled)
	}

	// Bulk retry failed jobs (default status="failed") retries job2.
	resp, err = http.Post(srv.URL+"/v1/jobs/retry", "application/json", nil)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("bulk retry failed failed: status=%v err=%v", resp.StatusCode, err)
	}
	var bulkRetryFailed knowledge.RetryJobsResult
	if err := json.NewDecoder(resp.Body).Decode(&bulkRetryFailed); err != nil {
		t.Fatalf("decode bulk retry failed: %v", err)
	}
	resp.Body.Close()
	if bulkRetryFailed.RetriedCount != 1 || len(bulkRetryFailed.JobIDs) != 1 || bulkRetryFailed.JobIDs[0] != job2.ID {
		t.Fatalf("unexpected bulk retry failed result: %+v", bulkRetryFailed)
	}

	// 4. Batch inspection (GET /v1/batches, GET /v1/batches/{id}).
	var batchID int64
	if err := pool.QueryRow(ctx, `
		INSERT INTO extraction_batches (provider_batch_id, input_file_id, profile_name, profile_version, model, status)
		VALUES ('batch_prov_1', 'file_in_1', 'llm_text', 1, 'gpt-4o-mini', 'in_progress')
		RETURNING id
	`).Scan(&batchID); err != nil {
		t.Fatalf("insert batch: %v", err)
	}
	if _, err := pool.Exec(ctx, `
		INSERT INTO extraction_batch_items (batch_id, custom_id, job_id, content_hash, document_id, revision_id, request_body, status)
		VALUES ($1, '1', $2, $3, 'ops-doc-2', $4, '{"model":"gpt-4o-mini"}'::jsonb, 'pending')
	`, batchID, job2.ID, *job2.ContentHash, *job2.RevisionID); err != nil {
		t.Fatalf("insert batch item: %v", err)
	}

	resp, err = http.Get(srv.URL + "/v1/batches?profile_name=llm_text")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/batches failed: status=%v err=%v", resp.StatusCode, err)
	}
	var batchList knowledge.BatchListResult
	if err := json.NewDecoder(resp.Body).Decode(&batchList); err != nil {
		t.Fatalf("decode batch list: %v", err)
	}
	resp.Body.Close()
	if len(batchList.Batches) != 1 || batchList.Batches[0].ID != batchID || batchList.Batches[0].ItemCount != 1 || batchList.Counts["in_progress"] != 1 {
		t.Fatalf("unexpected batch list: %+v", batchList)
	}

	// GET /v1/batches/{id} omits request_body by default.
	resp, err = http.Get(srv.URL + "/v1/batches/" + jsonNumber(batchID))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/batches/{id} failed: status=%v err=%v", resp.StatusCode, err)
	}
	var detail knowledge.BatchDetail
	if err := json.NewDecoder(resp.Body).Decode(&detail); err != nil {
		t.Fatalf("decode batch detail: %v", err)
	}
	resp.Body.Close()
	if detail.ID != batchID || len(detail.Items) != 1 || detail.ItemCounts["pending"] != 1 || len(detail.Items[0].RequestBody) != 0 {
		t.Fatalf("unexpected batch detail (default): %+v", detail)
	}

	// GET /v1/batches/{id}?include_requests=true includes request_body.
	resp, err = http.Get(srv.URL + "/v1/batches/" + jsonNumber(batchID) + "?include_requests=true")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/batches/{id}?include_requests=true failed: status=%v err=%v", resp.StatusCode, err)
	}
	var detailWithReq knowledge.BatchDetail
	if err := json.NewDecoder(resp.Body).Decode(&detailWithReq); err != nil {
		t.Fatalf("decode batch detail with requests: %v", err)
	}
	resp.Body.Close()
	if len(detailWithReq.Items) != 1 || len(detailWithReq.Items[0].RequestBody) == 0 {
		t.Fatalf("expected request_body when include_requests=true, got %+v", detailWithReq)
	}

	// GET nonexistent batch -> 404
	resp, err = http.Get(srv.URL + "/v1/batches/999999")
	if err != nil || resp.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 for nonexistent batch, got status=%v err=%v", resp.StatusCode, err)
	}
	resp.Body.Close()
}

func jsonNumber(id int64) string {
	b, _ := json.Marshal(id)
	return string(b)
}

func TestHTTPStage1Endpoints(t *testing.T) {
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
			fact_embedding_cache, query_parser_cache, query_embedding_cache, knowledge_events, extraction_batch_items, extraction_batches, extraction_jobs,
			embeddings, document_fact_suppressions, fact_evidences, document_facts, content_facts, content_extractions,
			extraction_profiles, revision_contents, contents, document_revisions, documents
		RESTART IDENTITY CASCADE
	`)
	if err != nil {
		t.Fatalf("truncate: %v", err)
	}

	srv := httptest.NewServer(httpapi.NewServer(knowledge.NewService(pool)))
	defer srv.Close()

	// 1. Ingest doc-1 with source_sequence=10.
	resp, err := http.Post(srv.URL+"/v1/documents/doc-1/revisions", "application/json", bytes.NewBufferString(`{
		"source": "relocateok",
		"source_revision": "r10",
		"source_sequence": 10,
		"contents": [{"kind": "text", "role": "description", "text_body": "2br flat"}],
		"deterministic_facts": [
			{"fact_key": "bedrooms", "fact_type": "number", "value_num": 1},
			{"fact_key": "price_usd", "fact_type": "number", "value_num": 600}
		]
	}`))
	if err != nil || resp.StatusCode != http.StatusCreated {
		t.Fatalf("ingest doc-1 failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()

	// 2. Out-of-order source_sequence=5 -> 409 Conflict.
	resp, err = http.Post(srv.URL+"/v1/documents/doc-1/revisions", "application/json", bytes.NewBufferString(`{
		"source": "relocateok",
		"source_revision": "r5",
		"source_sequence": 5,
		"contents": [{"kind": "text", "role": "description", "text_body": "stale"}]
	}`))
	if err != nil || resp.StatusCode != http.StatusConflict {
		t.Fatalf("expected 409 Conflict for stale sequence, got status=%v err=%v", resp.StatusCode, err)
	}
	resp.Body.Close()

	// 3. Assert manual override via POST /v1/documents/doc-1/facts.
	resp, err = http.Post(srv.URL+"/v1/documents/doc-1/facts", "application/json", bytes.NewBufferString(`{
		"source": "manual",
		"override": true,
		"reason": "operator fix",
		"facts": [{"fact_key": "bedrooms", "fact_type": "number", "value_num": 2}]
	}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/documents/doc-1/facts failed: status=%v err=%v", resp.StatusCode, err)
	}
	var assertRes knowledge.AssertDocumentFactsResult
	if err := json.NewDecoder(resp.Body).Decode(&assertRes); err != nil {
		t.Fatalf("decode assertRes: %v", err)
	}
	resp.Body.Close()
	if len(assertRes.AppliedFacts) != 1 || len(assertRes.InvalidatedFactIDs) != 1 || len(assertRes.Suppressions) != 1 {
		t.Fatalf("unexpected assertRes: %+v", assertRes)
	}

	// 4. Suppress price_usd key via POST /v1/documents/doc-1/suppressions and then lift via DELETE.
	resp, err = http.Post(srv.URL+"/v1/documents/doc-1/suppressions", "application/json", bytes.NewBufferString(`{
		"fact_key": "price_usd",
		"reason": "unverified price"
	}`))
	if err != nil || resp.StatusCode != http.StatusCreated {
		t.Fatalf("POST suppressions failed: status=%v err=%v", resp.StatusCode, err)
	}
	var supRes knowledge.SuppressFactResult
	if err := json.NewDecoder(resp.Body).Decode(&supRes); err != nil {
		t.Fatalf("decode supRes: %v", err)
	}
	resp.Body.Close()
	if len(supRes.InvalidatedFactIDs) != 1 || !supRes.Suppression.Active {
		t.Fatalf("unexpected supRes: %+v", supRes)
	}

	delReq, _ := http.NewRequest(http.MethodDelete, srv.URL+"/v1/documents/doc-1/suppressions/"+jsonNumber(supRes.Suppression.ID), nil)
	resp, err = http.DefaultClient.Do(delReq)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("DELETE suppression failed: status=%v err=%v", resp.StatusCode, err)
	}
	resp.Body.Close()

	// 5. Batch get via POST /v1/documents/batch.
	resp, err = http.Post(srv.URL+"/v1/documents/batch", "application/json", bytes.NewBufferString(`{
		"document_ids": ["doc-1", "doc-404"],
		"include_contents": false,
		"include_evidences": false
	}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/documents/batch failed: status=%v err=%v", resp.StatusCode, err)
	}
	var batchRes knowledge.BatchGetDocumentsResult
	if err := json.NewDecoder(resp.Body).Decode(&batchRes); err != nil {
		t.Fatalf("decode batchRes: %v", err)
	}
	resp.Body.Close()
	if len(batchRes.Documents) != 1 || len(batchRes.MissingIDs) != 1 || batchRes.MissingIDs[0] != "doc-404" {
		t.Fatalf("unexpected batchRes: %+v", batchRes)
	}
	if len(batchRes.Documents[0].Facts) != 1 || *batchRes.Documents[0].Facts[0].ValueNum != 2 {
		t.Fatalf("expected overridden bedrooms=2 in batchRes, got %+v", batchRes.Documents[0].Facts)
	}

	// 6. List documents via GET /v1/documents?source=relocateok,telegram&limit=10.
	resp, err = http.Get(srv.URL + "/v1/documents?source=relocateok,telegram&limit=10")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/documents failed: status=%v err=%v", resp.StatusCode, err)
	}
	var listRes knowledge.DocumentListResult
	if err := json.NewDecoder(resp.Body).Decode(&listRes); err != nil {
		t.Fatalf("decode listRes: %v", err)
	}
	resp.Body.Close()
	if len(listRes.Documents) != 1 || listRes.Documents[0].DocumentID != "doc-1" || listRes.SnapshotEventSeq <= 0 {
		t.Fatalf("unexpected listRes: %+v", listRes)
	}

	// 7. Stage 2 search over HTTP: multi-source + document_ids + op="in" + enriched evidence provenance + ids_only.
	resp, err = http.Post(srv.URL+"/v1/documents/doc-2/revisions", "application/json", bytes.NewBufferString(`{
		"source": "telegram",
		"source_revision": "r1",
		"contents": [{"content_hash": "photo-2", "kind": "image", "role": "gallery", "media_ref": "https://cdn/p2.jpg"}],
		"deterministic_facts": [
			{"content_hash": "photo-2", "fact_key": "district", "fact_type": "string", "value_text": "son_tra", "excerpt": "Son Tra beach"}
		]
	}`))
	if err != nil || resp.StatusCode != http.StatusCreated {
		t.Fatalf("ingest doc-2 failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()

	resp, err = http.Post(srv.URL+"/v1/search", "application/json", bytes.NewBufferString(`{
		"sources": ["relocateok", "telegram"],
		"document_ids": ["doc-1", "doc-2"],
		"condition": {"fact_key": "district", "op": "in", "value": ["son_tra", "hai_chau"]},
		"limit": 1000
	}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/search stage2 failed: status=%v err=%v", resp.StatusCode, err)
	}
	var searchRes knowledge.SearchResult
	if err := json.NewDecoder(resp.Body).Decode(&searchRes); err != nil {
		t.Fatalf("decode searchRes: %v", err)
	}
	resp.Body.Close()
	if searchRes.Total != 1 || searchRes.FullCount != 1 || searchRes.Hits[0].DocumentID != "doc-2" {
		t.Fatalf("unexpected stage2 searchRes: %+v", searchRes)
	}
	if len(searchRes.Hits[0].Matches) != 1 || searchRes.Hits[0].Matches[0].MediaRef != "https://cdn/p2.jpg" || searchRes.Hits[0].Matches[0].ContentKind != "image" {
		t.Fatalf("expected enriched photo evidence in HTTP search response, got %+v", searchRes.Hits[0].Matches)
	}
}
