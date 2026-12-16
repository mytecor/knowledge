package knowledge_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

func openTestService(t *testing.T) (*knowledge.Service, *pgxpool.Pool) {
	t.Helper()
	dbURL := os.Getenv("DATABASE_URL")
	if dbURL == "" {
		dbURL = "postgres://knowledge:knowledge@127.0.0.1:55433/knowledge?sslmode=disable"
	}
	ctx := context.Background()
	pool, err := pgxpool.New(ctx, dbURL)
	if err != nil {
		t.Skipf("skipping postgres integration test: %v", err)
	}
	if err := pool.Ping(ctx); err != nil {
		pool.Close()
		t.Skipf("skipping postgres integration test (db unreachable): %v", err)
	}
	t.Cleanup(func() { pool.Close() })

	// Clean tables for deterministic test runs.
	_, err = pool.Exec(ctx, `
		TRUNCATE TABLE
			fact_embedding_cache,
			query_parser_cache,
			query_embedding_cache,
			knowledge_events,
			extraction_batch_items,
			extraction_batches,
			extraction_jobs,
			embeddings,
			document_fact_suppressions,
			fact_evidences,
			document_facts,
			content_facts,
			content_extractions,
			extraction_profiles,
			revision_contents,
			contents,
			document_revisions,
			documents
		RESTART IDENTITY CASCADE
	`)
	if err != nil {
		t.Fatalf("truncate tables: %v", err)
	}
	return knowledge.NewService(pool), pool
}

func strPtr(s string) *string    { return &s }
func numPtr(n float64) *float64  { return &n }
func boolPtr(b bool) *bool       { return &b }

func TestRevisionInvalidationSurvivingEvidenceAndContentReuse(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// Revision 1: photoA confirms desk + kitchen; photoB confirms fridge + kitchen.
	r1, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-1",
		Source:         "test-source",
		SourceRevision: "rev-1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "photo-A", Kind: knowledge.ContentKindImage, Role: "photo", MediaRef: "media://a"},
			{ContentHash: "photo-B", Kind: knowledge.ContentKindImage, Role: "photo", MediaRef: "media://b"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{ContentHash: "photo-A", FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("desk")},
			{ContentHash: "photo-A", FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("kitchen")},
			{ContentHash: "photo-B", FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("fridge")},
			{ContentHash: "photo-B", FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("kitchen")},
		},
	})
	if err != nil {
		t.Fatalf("ingest rev-1: %v", err)
	}
	if r1.Idempotent || r1.RevisionNumber != 1 {
		t.Fatalf("unexpected rev-1 result: %+v", r1)
	}

	// Idempotent retry of rev-1 should not create a new revision.
	r1Dup, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-1",
		SourceRevision: "rev-1",
	})
	if err != nil || !r1Dup.Idempotent || r1Dup.RevisionID != r1.RevisionID {
		t.Fatalf("expected idempotent rev-1, got %+v err=%v", r1Dup, err)
	}

	// Capture timestamp between rev-1 and rev-2 for temporal as_of check.
	time.Sleep(15 * time.Millisecond)
	betweenRevs := time.Now().UTC()
	time.Sleep(15 * time.Millisecond)

	// Revision 2: replace photo-B with photo-C.
	// - "fridge" (only photo-B) MUST be invalidated immediately.
	// - "desk" (photo-A kept) MUST remain active.
	// - "kitchen" (supported by BOTH photo-A and photo-B) MUST remain active because photo-A survives!
	r2, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-1",
		SourceRevision: "rev-2",
		Contents: []knowledge.ContentInput{
			{ContentHash: "photo-A", Kind: knowledge.ContentKindImage, Role: "photo", MediaRef: "media://a"},
			{ContentHash: "photo-C", Kind: knowledge.ContentKindImage, Role: "photo", MediaRef: "media://c"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{ContentHash: "photo-C", FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("induction stove")},
		},
	})
	if err != nil {
		t.Fatalf("ingest rev-2: %v", err)
	}
	if len(r2.InvalidatedFactIDs) != 1 {
		t.Fatalf("expected exactly 1 invalidated fact (fridge), got %v", r2.InvalidatedFactIDs)
	}

	snap, err := svc.GetDocument(ctx, "doc-1", nil, false)
	if err != nil {
		t.Fatalf("get doc-1: %v", err)
	}
	activeFeatures := map[string]bool{}
	for _, f := range snap.Facts {
		if f.ValueText != nil {
			activeFeatures[*f.ValueText] = true
		}
	}
	if !activeFeatures["desk"] || !activeFeatures["kitchen"] || !activeFeatures["induction stove"] {
		t.Fatalf("expected desk, kitchen, induction stove to be active, got %v", activeFeatures)
	}
	if activeFeatures["fridge"] {
		t.Fatalf("fridge should have been invalidated")
	}

	// Historical as_of query MUST still see "fridge" at betweenRevs!
	histSnap, err := svc.GetDocument(ctx, "doc-1", &betweenRevs, false)
	if err != nil {
		t.Fatalf("get doc-1 as_of: %v", err)
	}
	histFeatures := map[string]bool{}
	for _, f := range histSnap.Facts {
		if f.ValueText != nil {
			histFeatures[*f.ValueText] = true
		}
	}
	if !histFeatures["fridge"] || histFeatures["induction stove"] {
		t.Fatalf("unexpected historical facts at %v: %v", betweenRevs, histFeatures)
	}

	// Late-arriving async extraction for removed photo-B MUST NOT revive facts on doc-1!
	lateRes, err := svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash:    "photo-B",
		ProfileName:    "vision.v1",
		ProfileVersion: 1,
		DocumentID:     "doc-1",
		RevisionID:     r1.RevisionID,
		Facts: []knowledge.FactInput{
			{FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("stale fridge")},
		},
	})
	if err != nil {
		t.Fatalf("apply late extraction: %v", err)
	}
	if !lateRes.Stale || lateRes.AppliedDocuments != 0 {
		t.Fatalf("expected stale=true, applied=0, got %+v", lateRes)
	}

	// Content reuse: doc-2 attaches photo-A (no deterministic facts supplied!)
	// and MUST immediately inherit cached content_facts from photo-A.
	rDoc2, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-2",
		SourceRevision: "rev-1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "photo-A", Kind: knowledge.ContentKindImage, Role: "photo", MediaRef: "media://a"},
		},
	})
	if err != nil {
		t.Fatalf("ingest doc-2: %v", err)
	}
	if rDoc2.ReusedFactCount < 2 {
		t.Fatalf("expected >= 2 reused facts from photo-A, got %d", rDoc2.ReusedFactCount)
	}

	// Event stream cursor check.
	page1, err := svc.ListEvents(ctx, 0, 2, "", "")
	if err != nil {
		t.Fatalf("list events page 1: %v", err)
	}
	if len(page1.Events) != 2 || page1.NextCursor != page1.Events[1].Seq {
		t.Fatalf("unexpected page1: %+v", page1)
	}
	page2, err := svc.ListEvents(ctx, page1.NextCursor, 10, "", "")
	if err != nil {
		t.Fatalf("list events page 2: %v", err)
	}
	if len(page2.Events) != 1 || page2.Events[0].DocumentID != "doc-2" {
		t.Fatalf("unexpected page2: %+v", page2)
	}
}

func TestSearch3ValuedLogicAndVector(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// doc-a: price=8, balcony=true, stairs=false (explicit negation)
	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-a",
		SourceRevision: "v1",
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "studio near beach"}},
		DeterministicFacts: []knowledge.FactInput{
			{FactKey: "price", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(8), ValueUnit: strPtr("M_VND")},
			{FactKey: "balcony", FactType: knowledge.FactTypeBool, ValueBool: boolPtr(true)},
			{FactKey: "stairs", FactType: knowledge.FactTypeBool, ValueBool: boolPtr(false)},
			{FactKey: "city", FactType: knowledge.FactTypeString, ValueText: strPtr("Da Nang")},
			{FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("work desk by window")},
		},
	})
	if err != nil {
		t.Fatalf("ingest doc-a: %v", err)
	}

	// doc-b: price=7, balcony=true, NO info about stairs (unknown!)
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-b",
		SourceRevision: "v1",
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "quiet flat"}},
		DeterministicFacts: []knowledge.FactInput{
			{FactKey: "price", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(7), ValueUnit: strPtr("M_VND")},
			{FactKey: "balcony", FactType: knowledge.FactTypeBool, ValueBool: boolPtr(true)},
			{FactKey: "city", FactType: knowledge.FactTypeString, ValueText: strPtr("Hanoi")},
		},
	})
	if err != nil {
		t.Fatalf("ingest doc-b: %v", err)
	}

	// Store fact embedding for doc-a's "work desk by window".
	snapA, err := svc.GetDocument(ctx, "doc-a", nil, false)
	if err != nil {
		t.Fatalf("get doc-a: %v", err)
	}
	var featureFactID int64
	for _, f := range snapA.Facts {
		if f.FactKey == "feature" {
			featureFactID = f.ID
		}
	}
	if featureFactID == 0 {
		t.Fatal("missing feature fact id on doc-a")
	}
	if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
		TargetKind:     "fact",
		DocumentID:     "doc-a",
		DocumentFactID: &featureFactID,
		Model:          "test-embed",
		Vector:         []float32{1, 0, 0},
	}); err != nil {
		t.Fatalf("upsert embedding: %v", err)
	}

	// Query: price <= 8 AND balcony == true AND NOT(stairs == true) AND city == "Da Nang" AND vector ~ [1,0,0]
	// doc-a: matched on all 5!
	// doc-b: stairs is UNKNOWN -> NOT(unknown) = unknown -> excluded when IncludeUnknown=false!
	res, err := svc.Search(ctx, knowledge.SearchQuery{
		Condition: &knowledge.Condition{
			And: []*knowledge.Condition{
				{FactKey: "price", Op: "lte", Value: 8.0, Unit: "M_VND"},
				{FactKey: "balcony", Op: "eq", Value: true},
				{Not: &knowledge.Condition{FactKey: "stairs", Op: "eq", Value: true}},
				{FactKey: "city", Op: "eq", Value: "Da Nang"},
				{Vector: &knowledge.VectorPredicate{TargetKind: "fact", Model: "test-embed", Vector: []float32{0.99, 0.1, 0}, MinSimilarity: 0.9}},
			},
		},
	})
	if err != nil {
		t.Fatalf("search: %v", err)
	}
	if res.Total != 1 || res.Hits[0].DocumentID != "doc-a" || res.Hits[0].State != knowledge.MatchMatched {
		t.Fatalf("expected only doc-a matched, got %+v", res)
	}

	// Verify 3-valued negation directly: NOT(stairs == true) with IncludeUnknown=true
	// doc-a -> matched (stairs=false), doc-b -> not present (unknown, no stairs fact)
	resNot, err := svc.Search(ctx, knowledge.SearchQuery{
		Condition: &knowledge.Condition{
			And: []*knowledge.Condition{
				{FactKey: "balcony", Op: "eq", Value: true},
				{Not: &knowledge.Condition{FactKey: "stairs", Op: "eq", Value: true}},
			},
		},
		IncludeUnknown: true,
	})
	if err != nil {
		t.Fatalf("search with unknown: %v", err)
	}
	if resNot.Total != 2 {
		t.Fatalf("expected 2 docs (1 matched, 1 unknown), got %+v", resNot)
	}
	if resNot.Hits[0].DocumentID != "doc-a" || resNot.Hits[0].State != knowledge.MatchMatched {
		t.Fatalf("expected doc-a matched first, got %+v", resNot.Hits[0])
	}
	if resNot.Hits[1].DocumentID != "doc-b" || resNot.Hits[1].State != knowledge.MatchUnknown {
		t.Fatalf("expected doc-b unknown second, got %+v", resNot.Hits[1])
	}
}

type fakeChatExtractor struct {
	resp string
}

func (f fakeChatExtractor) ChatCompletions(_ context.Context, _ map[string]any) (string, error) {
	return f.resp, nil
}

func (f fakeChatExtractor) DefaultModel() string {
	return "test-llm"
}

func TestExtractionWorkerProcessesLLMJob(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	cfg, _ := json.Marshal(knowledge.ProfileConfig{
		Extractor: knowledge.ExtractorLLM,
		Model:     "test-llm",
	})
	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.text",
		Version:     1,
		ContentKind: "text",
		Config:      cfg,
		Active:      true,
	})
	if err != nil {
		t.Fatalf("upsert profile: %v", err)
	}

	ing, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-llm",
		SourceRevision: "v1",
		Contents: []knowledge.ContentInput{
			{Kind: knowledge.ContentKindText, TextBody: "45 sqm apartment with sea view"},
		},
	})
	if err != nil {
		t.Fatalf("ingest: %v", err)
	}
	if ing.EnqueuedJobCount != 1 {
		t.Fatalf("expected 1 enqueued job, got %d", ing.EnqueuedJobCount)
	}

	worker := knowledge.NewExtractionWorker(svc, fakeChatExtractor{
		resp: `{"facts":[
			{"fact_key":"feature","fact_type":"statement","polarity":"positive","value_text":"sea view","confidence":0.92},
			{"fact_key":"area_sqm","fact_type":"number","polarity":"positive","value_num":45,"confidence":0.98}
		]}`,
	}, nil)

	processed, err := worker.ProcessOne(ctx)
	if err != nil || !processed {
		t.Fatalf("expected job processed, got processed=%v err=%v", processed, err)
	}

	snap, err := svc.GetDocument(ctx, "doc-llm", nil, false)
	if err != nil {
		t.Fatalf("get doc-llm: %v", err)
	}
	if len(snap.Facts) != 2 {
		t.Fatalf("expected 2 extracted facts, got %d: %+v", len(snap.Facts), snap.Facts)
	}

	// Ensure queue is now empty.
	processed2, err := worker.ProcessOne(ctx)
	if err != nil || processed2 {
		t.Fatalf("expected empty queue, got processed=%v err=%v", processed2, err)
	}
	_ = fmt.Sprintf("verified %d facts", len(snap.Facts))
}

func TestExtractionWorker_ReclaimsExpiredLeaseAfterCrash(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	cfg, _ := json.Marshal(knowledge.ProfileConfig{
		Extractor: knowledge.ExtractorLLM,
		Model:     "test-llm",
	})
	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name: "crash.text", Version: 1, ContentKind: "text", Config: cfg, Active: true,
	})
	if err != nil {
		t.Fatalf("upsert profile: %v", err)
	}
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-crash",
		SourceRevision: "v1",
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "rooftop pool"}},
	})
	if err != nil {
		t.Fatalf("ingest: %v", err)
	}

	// Simulate a worker that claimed the job and got SIGKILLed (lease expired 1 minute ago).
	_, err = pool.Exec(ctx, `
		UPDATE extraction_jobs
		SET status = 'running', attempts = 1, locked_until = now() - interval '1 minute'
		WHERE document_id = 'doc-crash'
	`)
	if err != nil {
		t.Fatalf("simulate crashed worker: %v", err)
	}

	worker := knowledge.NewExtractionWorker(svc, fakeChatExtractor{
		resp: `{"facts":[{"fact_key":"feature","fact_type":"statement","polarity":"positive","value_text":"rooftop pool"}]}`,
	}, nil)

	processed, err := worker.ProcessOne(ctx)
	if err != nil || !processed {
		t.Fatalf("expected crashed job to be reclaimed and processed, got processed=%v err=%v", processed, err)
	}

	snap, err := svc.GetDocument(ctx, "doc-crash", nil, false)
	if err != nil {
		t.Fatalf("get doc-crash: %v", err)
	}
	if len(snap.Facts) != 1 || snap.Facts[0].ValueText == nil || *snap.Facts[0].ValueText != "rooftop pool" {
		t.Fatalf("expected reclaimed job to produce fact, got %+v", snap.Facts)
	}
}

type flakyChatExtractor struct {
	calls int
	resp  string
}

func (f *flakyChatExtractor) ChatCompletions(_ context.Context, _ map[string]any) (string, error) {
	f.calls++
	if f.calls == 1 {
		return "", &llmclient.APIError{StatusCode: 429, Code: "busy", Message: "LLM is busy."}
	}
	return f.resp, nil
}

func (f *flakyChatExtractor) DefaultModel() string {
	return "test-llm"
}

func TestExtractionWorker_RetriesOn429BusyWithBackoff(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	cfg, _ := json.Marshal(knowledge.ProfileConfig{
		Extractor: knowledge.ExtractorLLM,
		Model:     "test-llm",
	})
	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name: "retry.text", Version: 1, ContentKind: "text", Config: cfg, Active: true,
	})
	if err != nil {
		t.Fatalf("upsert profile: %v", err)
	}
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-retry",
		SourceRevision: "v1",
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "private garden"}},
	})
	if err != nil {
		t.Fatalf("ingest: %v", err)
	}

	flaky := &flakyChatExtractor{
		resp: `{"facts":[{"fact_key":"feature","fact_type":"statement","polarity":"positive","value_text":"private garden"}]}`,
	}
	worker := knowledge.NewExtractionWorker(svc, flaky, nil)
	worker.SetRetryBase(20 * time.Millisecond)

	// Attempt 1 hits 429 busy -> job must be re-queued as pending with next_run_at.
	processed, err := worker.ProcessOne(ctx)
	if !processed || err == nil {
		t.Fatalf("expected attempt 1 to fail with 429, got processed=%v err=%v", processed, err)
	}

	var status string
	var attempts int
	if err := pool.QueryRow(ctx, `SELECT status, attempts FROM extraction_jobs WHERE document_id = 'doc-retry'`).Scan(&status, &attempts); err != nil {
		t.Fatalf("query job status: %v", err)
	}
	if status != "pending" || attempts != 1 {
		t.Fatalf("expected status=pending attempts=1, got status=%s attempts=%d", status, attempts)
	}

	// Wait for backoff and run attempt 2 -> must succeed.
	time.Sleep(35 * time.Millisecond)
	processed, err = worker.ProcessOne(ctx)
	if err != nil || !processed {
		t.Fatalf("expected attempt 2 to succeed, got processed=%v err=%v", processed, err)
	}

	snap, err := svc.GetDocument(ctx, "doc-retry", nil, false)
	if err != nil {
		t.Fatalf("get doc-retry: %v", err)
	}
	if len(snap.Facts) != 1 || *snap.Facts[0].ValueText != "private garden" {
		t.Fatalf("expected fact after retry, got %+v", snap.Facts)
	}
}

func TestEventStream_NoMVCCGapOnConcurrentTransactions(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	// Create two documents first so FK constraints are satisfied.
	_, err := pool.Exec(ctx, `INSERT INTO documents (id, source) VALUES ('doc-t1', 's'), ('doc-t2', 's')`)
	if err != nil {
		t.Fatalf("seed docs: %v", err)
	}

	// T1 begins and inserts seq=1, but does NOT commit yet.
	tx1, err := pool.Begin(ctx)
	if err != nil {
		t.Fatalf("begin tx1: %v", err)
	}
	defer tx1.Rollback(ctx)

	var seq1 int64
	if err := tx1.QueryRow(ctx, `
		INSERT INTO knowledge_events (event_type, document_id, payload)
		VALUES ('document.ingested', 'doc-t1', '{}'::jsonb)
		RETURNING seq
	`).Scan(&seq1); err != nil {
		t.Fatalf("insert event in tx1: %v", err)
	}

	// T2 inserts seq=2 and commits BEFORE T1!
	var seq2 int64
	if err := pool.QueryRow(ctx, `
		INSERT INTO knowledge_events (event_type, document_id, payload)
		VALUES ('document.ingested', 'doc-t2', '{}'::jsonb)
		RETURNING seq
	`).Scan(&seq2); err != nil {
		t.Fatalf("insert event in tx2: %v", err)
	}
	if seq2 <= seq1 {
		t.Fatalf("expected seq2 (%d) > seq1 (%d)", seq2, seq1)
	}

	// While T1 is still open, ListEvents MUST NOT return seq2 (otherwise consumer would advance cursor past seq1!).
	pageDuring, err := svc.ListEvents(ctx, 0, 10, "", "")
	if err != nil {
		t.Fatalf("list events during tx1: %v", err)
	}
	if len(pageDuring.Events) != 0 || pageDuring.NextCursor != 0 {
		t.Fatalf("expected 0 visible events while T1 is uncommitted to prevent MVCC gap, got %+v", pageDuring)
	}

	// Now commit T1 -> both seq1 and seq2 must become visible in exact monotonic order!
	if err := tx1.Commit(ctx); err != nil {
		t.Fatalf("commit tx1: %v", err)
	}

	pageAfter, err := svc.ListEvents(ctx, 0, 10, "", "")
	if err != nil {
		t.Fatalf("list events after tx1 commit: %v", err)
	}
	if len(pageAfter.Events) != 2 || pageAfter.Events[0].Seq != seq1 || pageAfter.Events[1].Seq != seq2 {
		t.Fatalf("expected [%d, %d] after commit, got %+v", seq1, seq2, pageAfter)
	}
}

func TestUpsertContentRefreshesMediaRef(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-media",
		SourceRevision: "v1",
		Contents: []knowledge.ContentInput{
			{
				ContentHash: "sha256:img-1",
				Kind:        knowledge.ContentKindImage,
				MimeType:    "image/jpeg",
				MediaRef:    "https://s3.example/img-1?X-Amz-Signature=old",
			},
		},
	})
	if err != nil {
		t.Fatalf("ingest v1: %v", err)
	}

	// Re-ingest with refreshed presigned URL for the same content_hash.
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-media",
		SourceRevision: "v2",
		Contents: []knowledge.ContentInput{
			{
				ContentHash: "sha256:img-1",
				Kind:        knowledge.ContentKindImage,
				MimeType:    "image/jpeg",
				MediaRef:    "https://s3.example/img-1?X-Amz-Signature=new",
			},
		},
	})
	if err != nil {
		t.Fatalf("ingest v2: %v", err)
	}

	snap, err := svc.GetDocument(ctx, "doc-media", nil, false)
	if err != nil {
		t.Fatalf("get doc-media: %v", err)
	}
	if len(snap.Contents) != 1 || snap.Contents[0].MediaRef == nil || *snap.Contents[0].MediaRef != "https://s3.example/img-1?X-Amz-Signature=new" {
		t.Fatalf("expected refreshed media_ref, got %+v", snap.Contents)
	}
}

func TestIngestRevisionConcurrentSharedContentNoDeadlock(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	const rounds = 20
	errCh := make(chan error, 2*rounds)
	for i := 0; i < rounds; i++ {
		rev := fmt.Sprintf("r-%d", i)
		done := make(chan struct{}, 2)
		go func() {
			defer func() { done <- struct{}{} }()
			_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
				DocumentID:     fmt.Sprintf("doc-ab-%d", i),
				SourceRevision: rev,
				Contents: []knowledge.ContentInput{
					{ContentHash: "sha256:shared-a", Kind: knowledge.ContentKindImage, Position: 0, MediaRef: "https://s3.example/a?sig=" + rev + "1"},
					{ContentHash: "sha256:shared-b", Kind: knowledge.ContentKindImage, Position: 1, MediaRef: "https://s3.example/b?sig=" + rev + "1"},
					{ContentHash: "sha256:shared-c", Kind: knowledge.ContentKindImage, Position: 2, MediaRef: "https://s3.example/c?sig=" + rev + "1"},
				},
			})
			if err != nil {
				errCh <- err
			}
		}()
		go func() {
			defer func() { done <- struct{}{} }()
			_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
				DocumentID:     fmt.Sprintf("doc-ba-%d", i),
				SourceRevision: rev,
				Contents: []knowledge.ContentInput{
					{ContentHash: "sha256:shared-c", Kind: knowledge.ContentKindImage, Position: 0, MediaRef: "https://s3.example/c?sig=" + rev + "2"},
					{ContentHash: "sha256:shared-b", Kind: knowledge.ContentKindImage, Position: 1, MediaRef: "https://s3.example/b?sig=" + rev + "2"},
					{ContentHash: "sha256:shared-a", Kind: knowledge.ContentKindImage, Position: 2, MediaRef: "https://s3.example/a?sig=" + rev + "2"},
				},
			})
			if err != nil {
				errCh <- err
			}
		}()
		<-done
		<-done
	}
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent ingest with opposite shared-content order failed: %v", err)
	}
}
