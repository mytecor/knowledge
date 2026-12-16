package httpapi

import (
	"compress/gzip"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/metrics"
)

// ServerOptions configures optional authentication, metrics, and role scoping for Server.
type ServerOptions struct {
	// APIKeys enables full-access Bearer token authentication when non-empty. GET /healthz always remains open.
	APIKeys []string
	// ReadOnlyAPIKeys grants Bearer token access exclusively to read-only routes
	// (events, document reads/batch, search, profiles, metrics). Write routes return 403.
	ReadOnlyAPIKeys []string
	// Metrics registers GET /metrics and records per-route HTTP request counts and latencies.
	Metrics *metrics.Metrics
	// WorkerOnly exposes only GET /healthz and GET /metrics (for worker-only containers).
	WorkerOnly bool
	// SearchOnly exposes only read-only search routes (/v1/search, /v1/search/parse),
	// plus /healthz and /metrics (for dedicated search nodes).
	SearchOnly bool
}

// Server exposes the knowledge HTTP/JSON API.
type Server struct {
	svc             *knowledge.Service
	mux             *http.ServeMux
	apiKeys         []string
	readOnlyAPIKeys []string
	metrics         *metrics.Metrics
}

// NewServer constructs an HTTP API handler for the knowledge service with default options.
func NewServer(svc *knowledge.Service) *Server {
	return NewServerWithOptions(svc, ServerOptions{})
}

// NewServerWithOptions constructs an HTTP API handler with optional Bearer auth, Prometheus metrics, and role scoping.
func NewServerWithOptions(svc *knowledge.Service, opts ServerOptions) *Server {
	keys := make([]string, 0, len(opts.APIKeys))
	for _, raw := range opts.APIKeys {
		if k := strings.TrimSpace(raw); k != "" {
			keys = append(keys, k)
		}
	}
	roKeys := make([]string, 0, len(opts.ReadOnlyAPIKeys))
	for _, raw := range opts.ReadOnlyAPIKeys {
		if k := strings.TrimSpace(raw); k != "" {
			roKeys = append(roKeys, k)
		}
	}
	s := &Server{
		svc:             svc,
		mux:             http.NewServeMux(),
		apiKeys:         keys,
		readOnlyAPIKeys: roKeys,
		metrics:         opts.Metrics,
	}
	s.routes(opts.WorkerOnly, opts.SearchOnly)
	return s
}

type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (r *statusRecorder) WriteHeader(code int) {
	r.status = code
	r.ResponseWriter.WriteHeader(code)
}

var gzipWriterPool = sync.Pool{
	New: func() any {
		w, _ := gzip.NewWriterLevel(io.Discard, gzip.BestSpeed)
		return w
	},
}

type gzipResponseWriter struct {
	http.ResponseWriter
	gw          *gzip.Writer
	wroteHeader bool
}

func (g *gzipResponseWriter) WriteHeader(code int) {
	if g.wroteHeader {
		return
	}
	g.wroteHeader = true
	if code == http.StatusNoContent || code == http.StatusNotModified {
		g.ResponseWriter.WriteHeader(code)
		return
	}
	g.Header().Del("Content-Length")
	g.Header().Set("Content-Encoding", "gzip")
	g.Header().Add("Vary", "Accept-Encoding")
	g.ResponseWriter.WriteHeader(code)
}

func (g *gzipResponseWriter) Write(p []byte) (int, error) {
	if !g.wroteHeader {
		g.WriteHeader(http.StatusOK)
	}
	if g.gw == nil {
		return g.ResponseWriter.Write(p)
	}
	return g.gw.Write(p)
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	started := time.Now()
	rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}

	if (len(s.apiKeys) > 0 || len(s.readOnlyAPIKeys) > 0) && !(r.Method == http.MethodGet && r.URL.Path == "/healthz") {
		level := s.authLevel(r)
		if level == authNone {
			rec.Header().Set("WWW-Authenticate", "Bearer")
			writeError(rec, http.StatusUnauthorized, "unauthorized")
			s.metrics.ObserveHTTPRequest(r.Method, "unauthorized", rec.status, time.Since(started))
			return
		}
		if level == authReadOnly && !isReadOnlyRoute(r) {
			writeError(rec, http.StatusForbidden, "read-only token cannot access write endpoint")
			s.metrics.ObserveHTTPRequest(r.Method, "forbidden", rec.status, time.Since(started))
			return
		}
	}

	var handlerWriter http.ResponseWriter = rec
	if r.URL.Path != "/metrics" && strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
		gw := gzipWriterPool.Get().(*gzip.Writer)
		gw.Reset(rec)
		gzw := &gzipResponseWriter{ResponseWriter: rec, gw: gw}
		handlerWriter = gzw
		defer func() {
			if gzw.wroteHeader && rec.status != http.StatusNoContent && rec.status != http.StatusNotModified {
				_ = gw.Close()
			}
			gw.Reset(io.Discard)
			gzipWriterPool.Put(gw)
		}()
	}

	s.mux.ServeHTTP(handlerWriter, r)
	s.metrics.ObserveHTTPRequest(r.Method, r.Pattern, rec.status, time.Since(started))
}

type authScope int

const (
	authNone authScope = iota
	authReadOnly
	authFull
)

func (s *Server) authLevel(r *http.Request) authScope {
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(auth) < len("Bearer ") || !strings.EqualFold(auth[:len("Bearer ")], "Bearer ") {
		return authNone
	}
	token := strings.TrimSpace(auth[len("Bearer "):])
	if token == "" {
		return authNone
	}
	for _, key := range s.apiKeys {
		if subtle.ConstantTimeCompare([]byte(token), []byte(key)) == 1 {
			return authFull
		}
	}
	for _, key := range s.readOnlyAPIKeys {
		if subtle.ConstantTimeCompare([]byte(token), []byte(key)) == 1 {
			return authReadOnly
		}
	}
	return authNone
}

func isReadOnlyRoute(r *http.Request) bool {
	if r.Method == http.MethodGet || r.Method == http.MethodHead {
		return true
	}
	if r.Method == http.MethodPost {
		switch r.URL.Path {
		case "/v1/search", "/v1/search/parse", "/v1/documents/batch":
			return true
		}
	}
	return false
}

func (s *Server) routes(workerOnly, searchOnly bool) {
	s.mux.HandleFunc("GET /healthz", s.handleHealth)
	if s.metrics != nil {
		s.mux.Handle("GET /metrics", s.metrics.Handler())
	}
	if workerOnly {
		return
	}

	// Search (natural-language GLiNER + batch embeddings, hybrid client_hints, exact, vector, temporal, 3VL)
	s.mux.HandleFunc("POST /v1/search", s.handleSearch)
	s.mux.HandleFunc("POST /v1/search/parse", s.handleParseQuery)
	if searchOnly {
		return
	}

	// Ingestion & Document lifecycle
	s.mux.HandleFunc("GET /v1/documents", s.handleListDocuments)
	s.mux.HandleFunc("POST /v1/documents/batch", s.handleBatchGetDocuments)
	s.mux.HandleFunc("POST /v1/documents/{id}/revisions", s.handleIngestRevision)
	s.mux.HandleFunc("GET /v1/documents/{id}", s.handleGetDocument)
	s.mux.HandleFunc("DELETE /v1/documents/{id}", s.handleDeleteDocument)
	s.mux.HandleFunc("POST /v1/documents/{id}/facts", s.handleAssertDocumentFacts)
	s.mux.HandleFunc("POST /v1/documents/{id}/suppressions", s.handleSuppressDocumentFact)
	s.mux.HandleFunc("DELETE /v1/documents/{id}/suppressions/{suppression_id}", s.handleLiftDocumentFactSuppression)

	// Async / external extraction results (with late-result protection)
	s.mux.HandleFunc("POST /v1/extractions", s.handleApplyExtraction)

	// Extraction profiles
	s.mux.HandleFunc("PUT /v1/profiles", s.handleUpsertProfile)
	s.mux.HandleFunc("GET /v1/profiles", s.handleListProfiles)
	s.mux.HandleFunc("POST /v1/profiles/{name}/{version}/backfill", s.handleBackfillProfile)

	// Embeddings
	s.mux.HandleFunc("POST /v1/embeddings", s.handleUpsertEmbedding)

	// Stateless HTTP cursor Event Stream for downstream datasets
	s.mux.HandleFunc("GET /v1/events", s.handleListEvents)

	// Ops / queue and batch management
	s.mux.HandleFunc("GET /v1/jobs", s.handleListJobs)
	s.mux.HandleFunc("GET /v1/jobs/{id}", s.handleGetJob)
	s.mux.HandleFunc("POST /v1/jobs/retry", s.handleRetryJobs)
	s.mux.HandleFunc("POST /v1/jobs/{id}/retry", s.handleRetryJob)
	s.mux.HandleFunc("POST /v1/jobs/cancel", s.handleCancelJobs)
	s.mux.HandleFunc("POST /v1/jobs/{id}/cancel", s.handleCancelJob)
	s.mux.HandleFunc("GET /v1/batches", s.handleListBatches)
	s.mux.HandleFunc("GET /v1/batches/{id}", s.handleGetBatch)
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if s.svc == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{
			"status": "unhealthy",
			"error":  "service not initialized",
		})
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()
	if err := s.svc.Ping(ctx); err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{
			"status": "unhealthy",
			"error":  err.Error(),
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleIngestRevision(w http.ResponseWriter, r *http.Request) {
	var req knowledge.IngestRevisionRequest
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if id := r.PathValue("id"); id != "" {
		req.DocumentID = id
	}
	res, err := s.svc.IngestRevision(r.Context(), req)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	status := http.StatusCreated
	if res.Idempotent {
		status = http.StatusOK
	}
	writeJSON(w, status, res)
}

func (s *Server) handleGetDocument(w http.ResponseWriter, r *http.Request) {
	docID := r.PathValue("id")
	var asOf *time.Time
	if raw := strings.TrimSpace(r.URL.Query().Get("as_of")); raw != "" {
		t, err := time.Parse(time.RFC3339, raw)
		if err != nil {
			writeError(w, http.StatusBadRequest, "as_of must be RFC3339 timestamp")
			return
		}
		asOf = &t
	}
	includeHistory := r.URL.Query().Get("history") == "true"

	snap, err := s.svc.GetDocument(r.Context(), docID, asOf, includeHistory)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func (s *Server) handleDeleteDocument(w http.ResponseWriter, r *http.Request) {
	docID := r.PathValue("id")
	evt, err := s.svc.DeleteDocument(r.Context(), docID)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, evt)
}

func (s *Server) handleListDocuments(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	filter := knowledge.ListDocumentsFilter{
		AfterID:        strings.TrimSpace(q.Get("after_id")),
		IncludeDeleted: q.Get("include_deleted") == "true",
		Limit:          100,
	}
	if rawSources := strings.TrimSpace(q.Get("source")); rawSources != "" {
		filter.Sources = strings.Split(rawSources, ",")
	}
	if raw := strings.TrimSpace(q.Get("limit")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v <= 0 {
			writeError(w, http.StatusBadRequest, "limit must be a positive integer")
			return
		}
		filter.Limit = int32(v)
	}
	res, err := s.svc.ListDocuments(r.Context(), filter)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleBatchGetDocuments(w http.ResponseWriter, r *http.Request) {
	var req knowledge.BatchGetDocumentsRequest
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	res, err := s.svc.BatchGetDocuments(r.Context(), req)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleAssertDocumentFacts(w http.ResponseWriter, r *http.Request) {
	var req knowledge.AssertDocumentFactsRequest
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	req.DocumentID = r.PathValue("id")
	res, err := s.svc.AssertDocumentFacts(r.Context(), req)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleSuppressDocumentFact(w http.ResponseWriter, r *http.Request) {
	var req knowledge.SuppressFactRequest
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	req.DocumentID = r.PathValue("id")
	res, err := s.svc.SuppressDocumentFact(r.Context(), req)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, res)
}

func (s *Server) handleLiftDocumentFactSuppression(w http.ResponseWriter, r *http.Request) {
	docID := r.PathValue("id")
	supID, err := parsePositiveID(r.PathValue("suppression_id"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "suppression_id must be a positive integer")
		return
	}
	res, err := s.svc.LiftDocumentFactSuppression(r.Context(), docID, supID)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleApplyExtraction(w http.ResponseWriter, r *http.Request) {
	var req knowledge.ApplyExtractionRequest
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	res, err := s.svc.ApplyContentExtraction(r.Context(), req)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleUpsertProfile(w http.ResponseWriter, r *http.Request) {
	var req knowledge.ExtractionProfile
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	res, err := s.svc.UpsertProfile(r.Context(), req)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleListProfiles(w http.ResponseWriter, r *http.Request) {
	profiles, err := s.svc.ListProfiles(r.Context())
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"profiles": profiles})
}

func (s *Server) handleBackfillProfile(w http.ResponseWriter, r *http.Request) {
	name := strings.TrimSpace(r.PathValue("name"))
	ver, err := strconv.Atoi(strings.TrimSpace(r.PathValue("version")))
	if err != nil || ver <= 0 {
		writeError(w, http.StatusBadRequest, "version must be a positive integer")
		return
	}
	var req knowledge.BackfillProfileRequest
	if err := decodeJSON(r, &req); err != nil && !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	res, err := s.svc.BackfillProfile(r.Context(), name, int32(ver), req)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleUpsertEmbedding(w http.ResponseWriter, r *http.Request) {
	var req knowledge.EmbeddingInput
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := s.svc.UpsertEmbedding(r.Context(), req); err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "stored"})
}

func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request) {
	started := time.Now()
	var q knowledge.SearchQuery
	if err := decodeJSON(r, &q); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	res, err := s.svc.Search(r.Context(), q)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	totalMs := float64(time.Since(started).Microseconds()) / 1000.0
	if res.PlanTrace != nil {
		w.Header().Set("Server-Timing", fmt.Sprintf("plan;dur=%.2f, index;dur=%.2f, total;dur=%.2f",
			res.PlanTrace.PlanMs, res.PlanTrace.IndexMs, totalMs))
	} else {
		w.Header().Set("Server-Timing", fmt.Sprintf("total;dur=%.2f", totalMs))
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleParseQuery(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Query string `json:"query"`
	}
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	ast, err := s.svc.ParseQuery(r.Context(), req.Query)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ast":    ast,
		"leaves": ast.Leaves(),
	})
}

func (s *Server) handleListEvents(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	var after int64
	if raw := strings.TrimSpace(q.Get("after")); raw != "" {
		v, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || v < 0 {
			writeError(w, http.StatusBadRequest, "after must be a non-negative integer")
			return
		}
		after = v
	}
	var limit int32 = 100
	if raw := strings.TrimSpace(q.Get("limit")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v <= 0 {
			writeError(w, http.StatusBadRequest, "limit must be a positive integer")
			return
		}
		limit = int32(v)
	}
	eventType := strings.TrimSpace(q.Get("type"))
	docID := strings.TrimSpace(q.Get("document_id"))

	page, err := s.svc.ListEvents(r.Context(), after, limit, eventType, docID)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	// Older servers reject unknown JSON fields in batch requests.
	page.SupportsKnownEmbeddingKeys = true
	writeJSON(w, http.StatusOK, page)
}

func (s *Server) handleListJobs(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	filter := knowledge.ListJobsFilter{
		Status:      strings.TrimSpace(q.Get("status")),
		JobKind:     strings.TrimSpace(q.Get("job_kind")),
		DocumentID:  strings.TrimSpace(q.Get("document_id")),
		ProfileName: strings.TrimSpace(q.Get("profile_name")),
		Limit:       100,
	}
	if raw := strings.TrimSpace(q.Get("limit")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v <= 0 {
			writeError(w, http.StatusBadRequest, "limit must be a positive integer")
			return
		}
		filter.Limit = int32(v)
	}
	if raw := strings.TrimSpace(q.Get("offset")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v < 0 {
			writeError(w, http.StatusBadRequest, "offset must be a non-negative integer")
			return
		}
		filter.Offset = int32(v)
	}

	res, err := s.svc.ListJobs(r.Context(), filter)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleGetJob(w http.ResponseWriter, r *http.Request) {
	id, err := parsePositiveID(r.PathValue("id"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "job id must be a positive integer")
		return
	}
	job, err := s.svc.GetJob(r.Context(), id)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

func (s *Server) handleRetryJob(w http.ResponseWriter, r *http.Request) {
	id, err := parsePositiveID(r.PathValue("id"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "job id must be a positive integer")
		return
	}
	job, err := s.svc.RetryJob(r.Context(), id)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

func (s *Server) handleRetryJobs(w http.ResponseWriter, r *http.Request) {
	var req knowledge.RetryJobsRequest
	if err := decodeJSON(r, &req); err != nil && !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	res, err := s.svc.RetryJobs(r.Context(), req)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleCancelJob(w http.ResponseWriter, r *http.Request) {
	id, err := parsePositiveID(r.PathValue("id"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "job id must be a positive integer")
		return
	}
	var req knowledge.CancelJobRequest
	if err := decodeJSON(r, &req); err != nil && !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	job, err := s.svc.CancelJob(r.Context(), id, req.Reason)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

func (s *Server) handleCancelJobs(w http.ResponseWriter, r *http.Request) {
	var req knowledge.CancelJobsRequest
	if err := decodeJSON(r, &req); err != nil && !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	res, err := s.svc.CancelJobs(r.Context(), req)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleListBatches(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	filter := knowledge.ListBatchesFilter{
		Status:      strings.TrimSpace(q.Get("status")),
		ProfileName: strings.TrimSpace(q.Get("profile_name")),
		Limit:       50,
	}
	if raw := strings.TrimSpace(q.Get("limit")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v <= 0 {
			writeError(w, http.StatusBadRequest, "limit must be a positive integer")
			return
		}
		filter.Limit = int32(v)
	}
	if raw := strings.TrimSpace(q.Get("offset")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v < 0 {
			writeError(w, http.StatusBadRequest, "offset must be a non-negative integer")
			return
		}
		filter.Offset = int32(v)
	}
	res, err := s.svc.ListBatches(r.Context(), filter)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleGetBatch(w http.ResponseWriter, r *http.Request) {
	id, err := parsePositiveID(r.PathValue("id"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "batch id must be a positive integer")
		return
	}
	includeRequests := r.URL.Query().Get("include_requests") == "true"
	detail, err := s.svc.GetBatch(r.Context(), id, includeRequests)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func parsePositiveID(raw string) (int64, error) {
	v, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
	if err != nil || v <= 0 {
		return 0, errors.New("invalid id")
	}
	return v, nil
}

func decodeJSON(r *http.Request, dst any) error {
	dec := json.NewDecoder(http.MaxBytesReader(nil, r.Body, 4<<20))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	return nil
}

func writeServiceError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, knowledge.ErrInvalidInput):
		writeError(w, http.StatusBadRequest, err.Error())
	case errors.Is(err, knowledge.ErrNotFound):
		writeError(w, http.StatusNotFound, err.Error())
	case errors.Is(err, knowledge.ErrConflict):
		writeError(w, http.StatusConflict, err.Error())
	default:
		writeError(w, http.StatusInternalServerError, err.Error())
	}
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
