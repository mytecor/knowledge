package metrics

import (
	"context"
	"net/http"
	"strconv"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"github.com/prometheus/client_golang/prometheus/promhttp"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
)

// QueueStatsProvider supplies live queue counts from PostgreSQL during Prometheus scrapes.
type QueueStatsProvider interface {
	QueueStats(ctx context.Context) (*knowledge.QueueStats, error)
}

// Metrics holds Prometheus collectors for the knowledge HTTP API, workers, and queue depth.
type Metrics struct {
	reg                 *prometheus.Registry
	httpRequestsTotal   *prometheus.CounterVec
	httpRequestDuration *prometheus.HistogramVec
	workerJobsTotal     *prometheus.CounterVec
	workerJobDuration   *prometheus.HistogramVec
	workerErrorsTotal   *prometheus.CounterVec
	queueScrapeErrors   prometheus.Counter
}

// New builds an isolated Prometheus registry populated with runtime, HTTP, worker, and DB queue metrics.
func New(stats QueueStatsProvider) *Metrics {
	reg := prometheus.NewRegistry()
	reg.MustRegister(
		collectors.NewGoCollector(),
		collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}),
	)

	m := &Metrics{
		reg: reg,
		httpRequestsTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Namespace: "knowledge",
			Name:      "http_requests_total",
			Help:      "Total HTTP requests handled by the knowledge API.",
		}, []string{"method", "route", "status"}),
		httpRequestDuration: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Namespace: "knowledge",
			Name:      "http_request_duration_seconds",
			Help:      "HTTP request latency in seconds.",
			Buckets:   prometheus.DefBuckets,
		}, []string{"method", "route"}),
		workerJobsTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Namespace: "knowledge",
			Name:      "worker_jobs_total",
			Help:      "Total background worker jobs processed by worker and outcome.",
		}, []string{"worker", "outcome"}),
		workerJobDuration: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Namespace: "knowledge",
			Name:      "worker_job_duration_seconds",
			Help:      "Background worker job processing duration in seconds.",
			Buckets:   []float64{0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300},
		}, []string{"worker", "outcome"}),
		workerErrorsTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Namespace: "knowledge",
			Name:      "worker_errors_total",
			Help:      "Total background worker errors by worker and stage.",
		}, []string{"worker", "stage"}),
		queueScrapeErrors: prometheus.NewCounter(prometheus.CounterOpts{
			Namespace: "knowledge",
			Name:      "queue_scrape_errors_total",
			Help:      "Total errors querying PostgreSQL queue metrics during Prometheus scrapes.",
		}),
	}

	reg.MustRegister(
		m.httpRequestsTotal,
		m.httpRequestDuration,
		m.workerJobsTotal,
		m.workerJobDuration,
		m.workerErrorsTotal,
	)

	if stats != nil {
		reg.MustRegister(&queueCollector{
			stats:        stats,
			scrapeErrors: m.queueScrapeErrors,
			jobsDesc: prometheus.NewDesc(
				"knowledge_queue_jobs",
				"Current number of rows in extraction_jobs by job_kind and status.",
				[]string{"job_kind", "status"},
				nil,
			),
			batchesDesc: prometheus.NewDesc(
				"knowledge_queue_batches",
				"Current number of rows in extraction_batches by status.",
				[]string{"status"},
				nil,
			),
		})
	} else {
		reg.MustRegister(m.queueScrapeErrors)
	}

	return m
}

// Handler returns an http.Handler serving Prometheus metrics in text/OpenMetrics format.
func (m *Metrics) Handler() http.Handler {
	return promhttp.HandlerFor(m.reg, promhttp.HandlerOpts{})
}

// ObserveHTTPRequest records HTTP request count and duration.
func (m *Metrics) ObserveHTTPRequest(method, route string, status int, d time.Duration) {
	if m == nil {
		return
	}
	if route == "" {
		route = "unmatched"
	}
	m.httpRequestsTotal.WithLabelValues(method, route, strconv.Itoa(status)).Inc()
	m.httpRequestDuration.WithLabelValues(method, route).Observe(d.Seconds())
}

// ObserveWorkerJob records a processed background job outcome and optional duration.
func (m *Metrics) ObserveWorkerJob(worker, outcome string, d time.Duration) {
	if m == nil {
		return
	}
	m.workerJobsTotal.WithLabelValues(worker, outcome).Inc()
	if d > 0 {
		m.workerJobDuration.WithLabelValues(worker, outcome).Observe(d.Seconds())
	}
}

// IncWorkerError increments the worker error counter for a stage.
func (m *Metrics) IncWorkerError(worker, stage string) {
	if m == nil {
		return
	}
	m.workerErrorsTotal.WithLabelValues(worker, stage).Inc()
}

type queueCollector struct {
	stats        QueueStatsProvider
	scrapeErrors prometheus.Counter
	jobsDesc     *prometheus.Desc
	batchesDesc  *prometheus.Desc
}

func (c *queueCollector) Describe(ch chan<- *prometheus.Desc) {
	ch <- c.jobsDesc
	ch <- c.batchesDesc
	c.scrapeErrors.Describe(ch)
}

func (c *queueCollector) Collect(ch chan<- prometheus.Metric) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	st, err := c.stats.QueueStats(ctx)
	if err != nil {
		c.scrapeErrors.Inc()
		c.scrapeErrors.Collect(ch)
		return
	}
	c.scrapeErrors.Collect(ch)

	// Ensure baseline series exist for alerting even when queues are empty.
	type jobKey struct{ kind, status string }
	jobCounts := map[jobKey]int64{
		{"extract_facts", "pending"}: 0,
		{"extract_facts", "running"}: 0,
		{"extract_facts", "batched"}: 0,
		{"extract_facts", "failed"}:  0,
		{"embed_fact", "pending"}:    0,
		{"embed_fact", "running"}:    0,
		{"embed_fact", "failed"}:     0,
	}
	for _, row := range st.Jobs {
		jobCounts[jobKey{row.JobKind, row.Status}] = row.Count
	}
	for k, v := range jobCounts {
		ch <- prometheus.MustNewConstMetric(c.jobsDesc, prometheus.GaugeValue, float64(v), k.kind, k.status)
	}

	batchCounts := map[string]int64{
		"collecting":  0,
		"prepared":    0,
		"uploaded":    0,
		"in_progress": 0,
		"failed":      0,
	}
	for status, count := range st.Batches {
		batchCounts[status] = count
	}
	for status, count := range batchCounts {
		ch <- prometheus.MustNewConstMetric(c.batchesDesc, prometheus.GaugeValue, float64(count), status)
	}
}
