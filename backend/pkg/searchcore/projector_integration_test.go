package searchcore_test

import (
	"context"
	"fmt"
	"net/http/httptest"
	"net/url"
	"os"
	"testing"

	"github.com/jackc/pgx/v5/pgxpool"

	"knowledge/backend/internal/httpapi"
	"knowledge/backend/internal/knowledge"
	"knowledge/backend/pkg/searchcore"
)

func unit768(slot int) []float32 {
	v := make([]float32, 768)
	v[slot] = 1.0
	return v
}

func withDatabaseName(rawURL, dbName string) (string, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return "", err
	}
	u.Path = "/" + dbName
	return u.String(), nil
}

func TestProjector_EndToEndTwoDBReplicationPercolatorAndReplicaSearch(t *testing.T) {
	dbURL := os.Getenv("DATABASE_URL")
	if dbURL == "" {
		dbURL = "postgres://knowledge:knowledge@127.0.0.1:55433/knowledge?sslmode=disable"
	}
	ctx := context.Background()
	upstreamPool, err := pgxpool.New(ctx, dbURL)
	if err != nil {
		t.Skipf("skipping postgres test: %v", err)
	}
	if err := upstreamPool.Ping(ctx); err != nil {
		upstreamPool.Close()
		t.Skipf("skipping postgres test (db unreachable): %v", err)
	}
	t.Cleanup(func() { upstreamPool.Close() })

	// Clean upstream public schema for deterministic run.
	if _, err := upstreamPool.Exec(ctx, `
		TRUNCATE TABLE
			fact_embedding_cache, query_parser_cache, query_embedding_cache,
			knowledge_events, extraction_batch_items, extraction_batches,
			extraction_jobs, embeddings, document_fact_suppressions,
			fact_evidences, document_facts, content_facts, content_extractions,
			extraction_profiles, revision_contents, contents,
			document_revisions, documents
		RESTART IDENTITY CASCADE
	`); err != nil {
		t.Fatalf("truncate upstream: %v", err)
	}

	// Create a completely separate replica PostgreSQL database to simulate a remote read-only search VPS.
	const replicaDB = "searchcore_replica_e2e"
	if _, err := upstreamPool.Exec(ctx, "DROP DATABASE IF EXISTS "+replicaDB+" WITH (FORCE)"); err != nil {
		t.Fatalf("drop replica database: %v", err)
	}
	if _, err := upstreamPool.Exec(ctx, "CREATE DATABASE "+replicaDB); err != nil {
		t.Fatalf("create replica database: %v", err)
	}
	t.Cleanup(func() {
		_, _ = upstreamPool.Exec(context.Background(), "DROP DATABASE IF EXISTS "+replicaDB+" WITH (FORCE)")
	})

	replicaURL, err := withDatabaseName(dbURL, replicaDB)
	if err != nil {
		t.Fatalf("build replica url: %v", err)
	}
	applied, err := searchcore.MigrateUp(ctx, replicaURL)
	if err != nil {
		t.Fatalf("migrate replica database: %v", err)
	}
	if applied == 0 {
		t.Fatalf("expected fresh replica database to apply migrations, got 0")
	}
	replicaPool, err := pgxpool.New(ctx, replicaURL)
	if err != nil {
		t.Fatalf("connect replica pool: %v", err)
	}
	t.Cleanup(func() { replicaPool.Close() })

	// Start upstream knowledge HTTP API protected by separate full + read-only API keys.
	upstreamSvc := knowledge.NewService(upstreamPool)
	upstreamSvc.SetEmbeddingConfig("emb-768", 768)
	upstreamHTTP := httptest.NewServer(httpapi.NewServerWithOptions(upstreamSvc, httpapi.ServerOptions{
		APIKeys:         []string{"upstream-write-key"},
		ReadOnlyAPIKeys: []string{"replica-ro-key"},
	}))
	t.Cleanup(upstreamHTTP.Close)

	balconyVec := unit768(0)
	poolVec := unit768(1)
	str := func(s string) *string { return &s }

	ingest := func(id, factText string, vec []float32) {
		t.Helper()
		if _, err := upstreamSvc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     id,
			Source:         "feed-1",
			SourceRevision: "r1",
			Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: factText}},
			DeterministicFacts: []knowledge.FactInput{
				{FactKey: "fact:feature", FactType: knowledge.FactTypeStatement, ValueText: str(factText)},
			},
		}); err != nil {
			t.Fatalf("ingest %s: %v", id, err)
		}
		snap, err := upstreamSvc.GetDocument(ctx, id, nil, false)
		if err != nil || len(snap.Facts) == 0 {
			t.Fatalf("get %s: %v", id, err)
		}
		fid := snap.Facts[0].ID
		if err := upstreamSvc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
			DocumentID: id, DocumentFactID: &fid, Model: "emb-768", Vector: vec,
		}); err != nil {
			t.Fatalf("upsert embedding %s: %v", id, err)
		}
	}

	// Seed 2 initial documents in upstream.
	ingest("doc-1", "sunny balcony", balconyVec)
	ingest("doc-2", "rooftop pool", poolVec)

	// Wire Percolator + Projector using ONLY the read-only token!
	percolator := searchcore.NewPercolator()
	if err := percolator.Upsert(searchcore.Subscription{
		ID: "sub-balcony",
		Condition: &searchcore.Condition{
			Vector: &searchcore.VectorPredicate{
				Model:         "emb-768",
				FactKeyPrefix: "fact:",
				Vector:        balconyVec,
				MinSimilarity: 0.9,
			},
		},
	}); err != nil {
		t.Fatalf("upsert sub: %v", err)
	}

	var matchedByPercolator []string
	projector := searchcore.NewProjector(replicaPool, searchcore.ProjectorConfig{
		UpstreamURL:    upstreamHTTP.URL,
		ReadOnlyAPIKey: "replica-ro-key",
		HTTPClient:     upstreamHTTP.Client(),
		OnDocumentSynced: func(_ context.Context, snap searchcore.DocumentSnapshot, vectors map[string][]float32) error {
			for _, m := range percolator.MatchDocument(snap, vectors) {
				matchedByPercolator = append(matchedByPercolator, fmt.Sprintf("%s:%s", m.SubscriptionID, m.DocumentID))
			}
			return nil
		},
	})

	// 1. Bootstrap sync from upstream -> replica.
	stats1, err := projector.SyncOnce(ctx)
	if err != nil {
		t.Fatalf("bootstrap SyncOnce: %v", err)
	}
	if !stats1.Bootstrapped || stats1.DocsSynced != 2 || stats1.CursorAfter == 0 {
		t.Fatalf("unexpected bootstrap stats: %+v", stats1)
	}
	if len(matchedByPercolator) != 1 || matchedByPercolator[0] != "sub-balcony:doc-1" {
		t.Fatalf("expected percolator to match [sub-balcony:doc-1], got %v", matchedByPercolator)
	}

	// 2. Search the REPLICA DB directly using embedded searchcore.Engine with ZERO server ML (Level 2 client vector)!
	replicaEngine := searchcore.NewEngine(replicaPool, searchcore.Options{
		EmbeddingModel: "emb-768",
		EmbeddingDims:  768,
	})
	res, err := replicaEngine.Search(ctx, searchcore.SearchQuery{
		Query:         "balcony",
		FactKeyPrefix: "fact:",
		MinSimilarity: 0.9,
		ClientHints: &searchcore.ClientHints{
			Vectors: map[string][]float32{"balcony": balconyVec},
		},
	})
	if err != nil {
		t.Fatalf("replica search failed: %v", err)
	}
	if res.Total != 1 || res.Hits[0].DocumentID != "doc-1" {
		t.Fatalf("expected replica search to return [doc-1], got %+v", res.Hits)
	}

	// 3. Mutate upstream: add doc-3 (balcony) and delete doc-1 -> incremental SyncOnce!
	ingest("doc-3", "corner balcony", balconyVec)
	if _, err := upstreamSvc.DeleteDocument(ctx, "doc-1"); err != nil {
		t.Fatalf("delete doc-1: %v", err)
	}
	matchedByPercolator = nil
	stats2, err := projector.SyncOnce(ctx)
	if err != nil {
		t.Fatalf("incremental SyncOnce: %v", err)
	}
	if stats2.Bootstrapped || stats2.EventsSeen == 0 || stats2.CursorAfter <= stats1.CursorAfter {
		t.Fatalf("unexpected incremental stats: %+v", stats2)
	}
	if len(matchedByPercolator) != 1 || matchedByPercolator[0] != "sub-balcony:doc-3" {
		t.Fatalf("expected incremental percolator match [sub-balcony:doc-3], got %v", matchedByPercolator)
	}

	// 4. Replica search now returns ONLY doc-3 (doc-1 is deleted in replica!).
	res2, err := replicaEngine.Search(ctx, searchcore.SearchQuery{
		Query:         "balcony",
		FactKeyPrefix: "fact:",
		MinSimilarity: 0.9,
		ClientHints: &searchcore.ClientHints{
			Vectors: map[string][]float32{"balcony": balconyVec},
		},
	})
	if err != nil {
		t.Fatalf("replica search after incremental sync failed: %v", err)
	}
	if res2.Total != 1 || res2.Hits[0].DocumentID != "doc-3" {
		t.Fatalf("expected replica search to return [doc-3] after delete+ingest, got %+v", res2.Hits)
	}

	// 5. Verify resumable bootstrap checkpoint resumes after a simulated mid-bootstrap failure.
	cursorStore := searchcore.NewPostgresCursorStore(replicaPool, "resume-check")
	if err := cursorStore.SetBootstrapCheckpoint(ctx, searchcore.BootstrapCheckpoint{
		AfterID:   "doc-1",
		Watermark: stats2.CursorAfter,
	}); err != nil {
		t.Fatalf("SetBootstrapCheckpoint: %v", err)
	}
	resumedProjector := searchcore.NewProjector(replicaPool, searchcore.ProjectorConfig{
		UpstreamURL:    upstreamHTTP.URL,
		ReadOnlyAPIKey: "replica-ro-key",
		HTTPClient:     upstreamHTTP.Client(),
		BatchSize:      1,
		CursorStore:    cursorStore,
	})
	resumeStats, err := resumedProjector.SyncOnce(ctx)
	if err != nil {
		t.Fatalf("resumed SyncOnce: %v", err)
	}
	// Upstream active docs after doc-1 deletion are doc-2 and doc-3; starting after doc-1 syncs both and clears checkpoint.
	if !resumeStats.Bootstrapped || resumeStats.DocsSynced != 2 || resumeStats.CursorAfter != stats2.CursorAfter {
		t.Fatalf("unexpected resumed bootstrap stats: %+v", resumeStats)
	}
	cpAfter, err := cursorStore.GetBootstrapCheckpoint(ctx)
	if err != nil || cpAfter.AfterID != "" || cpAfter.Watermark != 0 {
		t.Fatalf("expected cleared bootstrap checkpoint after completion, got %+v err=%v", cpAfter, err)
	}
}
