package metrics_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/metrics"
)

type fakeQueueStats struct {
	stats *knowledge.QueueStats
	err   error
}

func (f fakeQueueStats) QueueStats(context.Context) (*knowledge.QueueStats, error) {
	if f.err != nil {
		return nil, f.err
	}
	return f.stats, nil
}

func TestMetrics_HTTPWorkerAndQueueCollector(t *testing.T) {
	m := metrics.New(fakeQueueStats{
		stats: &knowledge.QueueStats{
			Jobs: []knowledge.QueueJobCount{
				{JobKind: "extract_facts", Status: "pending", Count: 7},
				{JobKind: "embed_fact", Status: "failed", Count: 2},
			},
			Batches: map[string]int64{
				"in_progress": 3,
			},
		},
	})

	m.ObserveHTTPRequest(http.MethodPost, "POST /v1/search", http.StatusOK, 120*time.Millisecond)
	m.ObserveWorkerJob("sync_extract", "completed", 500*time.Millisecond)
	m.IncWorkerError("embed_fact", "embed")

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	m.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 from /metrics, got %d", rec.Code)
	}
	body := rec.Body.String()
	for _, want := range []string{
		`knowledge_http_requests_total{method="POST",route="POST /v1/search",status="200"} 1`,
		`knowledge_http_request_duration_seconds_count{method="POST",route="POST /v1/search"} 1`,
		`knowledge_worker_jobs_total{outcome="completed",worker="sync_extract"} 1`,
		`knowledge_worker_job_duration_seconds_count{outcome="completed",worker="sync_extract"} 1`,
		`knowledge_worker_errors_total{stage="embed",worker="embed_fact"} 1`,
		`knowledge_queue_jobs{job_kind="extract_facts",status="pending"} 7`,
		`knowledge_queue_jobs{job_kind="embed_fact",status="failed"} 2`,
		`knowledge_queue_jobs{job_kind="extract_facts",status="failed"} 0`,
		`knowledge_queue_batches{status="in_progress"} 3`,
		`knowledge_queue_batches{status="collecting"} 0`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("metrics output missing %q\n---\n%s", want, body)
		}
	}
}

func TestMetrics_QueueScrapeErrorIncrementsCounter(t *testing.T) {
	m := metrics.New(fakeQueueStats{err: errors.New("db down")})

	rec := httptest.NewRecorder()
	m.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), "knowledge_queue_scrape_errors_total 1") {
		t.Fatalf("expected scrape error counter = 1, got:\n%s", rec.Body.String())
	}
}
