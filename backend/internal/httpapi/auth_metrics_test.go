package httpapi_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/httpapi"
	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/metrics"
)

type staticQueueStats struct{}

func (staticQueueStats) QueueStats(context.Context) (*knowledge.QueueStats, error) {
	return &knowledge.QueueStats{
		Jobs:    []knowledge.QueueJobCount{{JobKind: "extract_facts", Status: "pending", Count: 4}},
		Batches: map[string]int64{},
	}, nil
}

func TestServer_BearerAuthAndMetrics(t *testing.T) {
	m := metrics.New(staticQueueStats{})
	srv := httpapi.NewServerWithOptions(nil, httpapi.ServerOptions{
		APIKeys: []string{"secret-key-1", "secret-key-2"},
		Metrics: m,
	})

	// GET /healthz always bypasses Bearer auth (returns 503 here only because svc is nil, not 401).
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code == http.StatusUnauthorized {
		t.Fatalf("expected /healthz to bypass auth, got 401")
	}

	// Unauthorized request to /v1/profiles is rejected with 401.
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/profiles", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}
	if rec.Header().Get("WWW-Authenticate") != "Bearer" {
		t.Fatalf("expected WWW-Authenticate: Bearer header, got %q", rec.Header().Get("WWW-Authenticate"))
	}

	// Wrong token is rejected.
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	req.Header.Set("Authorization", "Bearer wrong-key")
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 with wrong token, got %d", rec.Code)
	}

	// Valid second key can access /metrics and sees recorded unauthorized calls + queue gauge.
	req = httptest.NewRequest(http.MethodGet, "/metrics", nil)
	req.Header.Set("Authorization", "Bearer secret-key-2")
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 with valid bearer token on /metrics, got %d", rec.Code)
	}
	body := rec.Body.String()
	if !strings.Contains(body, `knowledge_http_requests_total{method="GET",route="unauthorized",status="401"} 2`) {
		t.Errorf("expected 2 unauthorized requests recorded in metrics, got:\n%s", body)
	}
	if !strings.Contains(body, `knowledge_queue_jobs{job_kind="extract_facts",status="pending"} 4`) {
		t.Errorf("expected queue gauge in /metrics, got:\n%s", body)
	}
}

func TestServer_WorkerOnlyModeHidesV1Routes(t *testing.T) {
	m := metrics.New(staticQueueStats{})
	srv := httpapi.NewServerWithOptions(nil, httpapi.ServerOptions{
		Metrics:    m,
		WorkerOnly: true,
	})

	// /metrics is available without auth when APIKeys is empty.
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /metrics in worker-only mode, got %d", rec.Code)
	}

	// /v1/profiles is not registered in worker-only mode.
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/profiles", nil))
	if rec.Code != http.StatusNotFound {
		t.Fatalf("expected 404 on /v1/profiles in worker-only mode, got %d", rec.Code)
	}
}
