package httpapi_test

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/httpapi"
)

func TestServer_ReadOnlyAPIKeys(t *testing.T) {
	srv := httpapi.NewServerWithOptions(nil, httpapi.ServerOptions{
		APIKeys:         []string{"write-secret"},
		ReadOnlyAPIKeys: []string{"ro-secret"},
	})

	// Unauthenticated request -> 401.
	req := httptest.NewRequest(http.MethodGet, "/v1/events", nil)
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}

	// Read-only token on write endpoints -> 403 Forbidden.
	for _, tc := range []struct {
		method string
		path   string
	}{
		{http.MethodPost, "/v1/documents/d1/revisions"},
		{http.MethodDelete, "/v1/documents/d1"},
		{http.MethodPost, "/v1/documents/d1/facts"},
		{http.MethodPost, "/v1/embeddings"},
		{http.MethodPut, "/v1/profiles"},
	} {
		req := httptest.NewRequest(tc.method, tc.path, bytes.NewReader([]byte(`{}`)))
		req.Header.Set("Authorization", "Bearer ro-secret")
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("%s %s with read-only token: expected 403, got %d", tc.method, tc.path, rec.Code)
		}
	}

	// Read-only token on allowed read-only POST route passes auth (reaches JSON decode -> 400 on invalid JSON, NOT 401/403).
	for _, path := range []string{"/v1/search", "/v1/search/parse", "/v1/documents/batch"} {
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader([]byte(`{bad`)))
		req.Header.Set("Authorization", "Bearer ro-secret")
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("POST %s with read-only token: expected 400 (passed auth), got %d", path, rec.Code)
		}
	}
}
