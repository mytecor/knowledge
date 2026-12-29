package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/mytecor/knowledge/backend/internal/httpapi"
	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
	"github.com/mytecor/knowledge/backend/internal/metrics"
	"github.com/mytecor/knowledge/backend/internal/migrate"
)

const (
	defaultDatabaseURL = "postgres://knowledge:knowledge@127.0.0.1:55433/knowledge?sslmode=disable"
	defaultHTTPAddr    = "127.0.0.1:8080"
)

func main() {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))

	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "migrate":
			os.Exit(runMigrateCommand(logger))
		case "healthcheck":
			os.Exit(runHealthcheckCommand())
		}
	}

	defaultMode := strings.ToLower(strings.TrimSpace(os.Getenv("LLM_MODE")))
	if defaultMode == "" {
		defaultMode = "sync"
	}
	defaultRole := strings.ToLower(strings.TrimSpace(os.Getenv("KNOWLEDGE_ROLE")))
	if defaultRole == "" {
		defaultRole = "all"
	}
	defaultAutoMigrate := envBool("AUTO_MIGRATE", false)

	llmModeFlag := flag.String("llm-mode", defaultMode, "extraction worker mode: sync | batch | hybrid | disabled")
	roleFlag := flag.String("role", defaultRole, "process role: all | api | search | worker")
	autoMigrateFlag := flag.Bool("auto-migrate", defaultAutoMigrate, "apply embedded SQL migrations on startup")
	flag.Parse()

	role := strings.ToLower(strings.TrimSpace(*roleFlag))
	if role != "all" && role != "api" && role != "search" && role != "worker" {
		logger.Error("invalid role (expected all, api, search, or worker)", "role", role)
		os.Exit(1)
	}
	enableAPI := role == "all" || role == "api" || role == "search"
	searchOnly := role == "search"
	enableWorkers := role == "all" || role == "worker"

	dbURL := databaseURLFromEnv()
	httpAddr := httpAddrFromEnv()

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if *autoMigrateFlag {
		migCtx, migCancel := context.WithTimeout(ctx, 2*time.Minute)
		results, err := migrate.Up(migCtx, dbURL)
		migCancel()
		if err != nil {
			logger.Error("auto-migrate failed", "error", err)
			os.Exit(1)
		}
		logger.Info("database migrations up to date", "applied", len(results))
	}

	pool, err := pgxpool.New(ctx, dbURL)
	if err != nil {
		logger.Error("failed to connect to postgres", "error", err)
		os.Exit(1)
	}
	defer pool.Close()

	if err := pool.Ping(ctx); err != nil {
		logger.Error("postgres ping failed", "error", err)
		os.Exit(1)
	}

	svc := knowledge.NewService(pool)
	promMetrics := metrics.New(svc)

	// Shared timeout configuration.
	llmInteractiveTimeout := envDuration("LLM_INTERACTIVE_TIMEOUT", 30*time.Second)
	llmWorkerTimeout := envDuration("LLM_WORKER_TIMEOUT", 4*time.Minute)
	embWorkerTimeout := envDuration("EMBEDDING_WORKER_TIMEOUT", 5*time.Minute)
	httpReadTimeout := envDuration("HTTP_READ_TIMEOUT", 30*time.Second)
	httpWriteTimeout := envDuration("HTTP_WRITE_TIMEOUT", 3*time.Minute)
	httpIdleTimeout := envDuration("HTTP_IDLE_TIMEOUT", 60*time.Second)
	shutdownTimeout := envDuration("SHUTDOWN_TIMEOUT", 30*time.Second)

	// Optional background extraction worker(s) and realtime LLM query parser when LLM_BASE_URL is configured.
	// Interactive search uses SEARCH_LLM_API_KEY (fallback LLM_API_KEY); background workers prefer LLM_WORKER_API_KEY.
	llmBaseURL := strings.TrimSpace(os.Getenv("LLM_BASE_URL"))
	llmAPIKey := os.Getenv("LLM_API_KEY")
	llmWorkerAPIKey := os.Getenv("LLM_WORKER_API_KEY")
	if llmWorkerAPIKey == "" {
		llmWorkerAPIKey = llmAPIKey
	}

	workerCtx, cancelWorkers := context.WithCancel(ctx)
	defer cancelWorkers()
	var workerWG sync.WaitGroup

	var queryParser knowledge.QueryParser
	parserEnabled := envBool("SEARCH_PARSER_ENABLED", true)
	if enableAPI && parserEnabled {
		parserBaseURL := strings.TrimSpace(os.Getenv("SEARCH_LLM_BASE_URL"))
		if parserBaseURL == "" {
			parserBaseURL = llmBaseURL
		}
		parserAPIKey := os.Getenv("SEARCH_LLM_API_KEY")
		if parserAPIKey == "" {
			parserAPIKey = llmAPIKey
		}
		parserModel := strings.TrimSpace(os.Getenv("SEARCH_LLM_MODEL"))
		if parserModel == "" {
			parserModel = strings.TrimSpace(os.Getenv("LLM_MODEL"))
		}
		if parserBaseURL != "" && parserModel != "" {
			queryParserClient := llmclient.NewClient(llmclient.Config{
				BaseURL:    parserBaseURL,
				APIKey:     parserAPIKey,
				Model:      parserModel,
				HTTPClient: &http.Client{Timeout: llmInteractiveTimeout},
			})
			queryParser = knowledge.NewLLMQueryParser(queryParserClient, knowledge.LLMQueryParserConfig{
				Model:          parserModel,
				ResponseFormat: strings.TrimSpace(os.Getenv("SEARCH_LLM_RESPONSE_FORMAT")),
				MaxTokens:      envInt("SEARCH_LLM_MAX_TOKENS", 512),
			})
		} else if parserBaseURL != "" {
			logger.Warn("SEARCH_PARSER_ENABLED is true but neither SEARCH_LLM_MODEL nor LLM_MODEL is set; server-side NL query parser disabled")
		}
	}

	if llmBaseURL != "" {

		if enableWorkers {
			mode := strings.ToLower(strings.TrimSpace(*llmModeFlag))
			mediaAPIKey := strings.TrimSpace(os.Getenv("MEDIA_API_TOKEN"))
			if mediaAPIKey == "" {
				mediaAPIKey = strings.TrimSpace(os.Getenv("MEDIA_API_KEY"))
			}
			workerClient := llmclient.NewClient(llmclient.Config{
				BaseURL:        llmBaseURL,
				APIKey:         llmWorkerAPIKey,
				Model:          os.Getenv("LLM_MODEL"),
				HTTPClient:     &http.Client{Timeout: llmWorkerTimeout},
				MediaBaseURL:   strings.TrimSpace(os.Getenv("MEDIA_BASE_URL")),
				MediaAPIKey:    mediaAPIKey,
				MediaPublicURL: strings.TrimSpace(os.Getenv("MEDIA_PUBLIC_URL")),
			})

			startSync := func() {
				concurrency := envInt("LLM_SYNC_CONCURRENCY", 1)
				worker := knowledge.NewExtractionWorker(svc, workerClient, logger)
				worker.SetConcurrency(concurrency)
				worker.SetMetrics(promMetrics)
				workerWG.Add(1)
				go func() {
					defer workerWG.Done()
					worker.Run(workerCtx)
				}()
				logger.Info("sync extraction worker enabled",
					"llm_base_url", llmBaseURL,
					"concurrency", concurrency,
					"timeout", llmWorkerTimeout,
				)
			}
			startBatch := func(onlyExplicitBatch bool) {
				cfg := knowledge.BatchWorkerConfig{
					MinBatchSize:      int32(envInt("LLM_BATCH_MIN_SIZE", 1)),
					MaxBatchSize:      int32(envInt("LLM_BATCH_SIZE", 100)),
					MaxBatchWait:      envDuration("LLM_BATCH_MAX_WAIT", 0),
					MaxOpenBatches:    int32(envInt("LLM_BATCH_MAX_OPEN", 0)),
					OnlyExplicitBatch: onlyExplicitBatch,
					CollectInterval:   envDuration("LLM_BATCH_COLLECT_INTERVAL", 15*time.Second),
					PollInterval:      envDuration("LLM_BATCH_POLL_INTERVAL", 10*time.Second),
				}
				worker := knowledge.NewBatchExtractionWorker(svc, workerClient, logger, cfg)
				worker.SetMetrics(promMetrics)
				workerWG.Add(1)
				go func() {
					defer workerWG.Done()
					worker.Run(workerCtx)
				}()
				logger.Info("batch extraction worker enabled",
					"llm_base_url", llmBaseURL,
					"min_batch_size", cfg.MinBatchSize,
					"max_batch_size", cfg.MaxBatchSize,
					"max_batch_wait", cfg.MaxBatchWait,
					"max_open_batches", cfg.MaxOpenBatches,
					"only_explicit_batch", cfg.OnlyExplicitBatch,
					"collect_interval", cfg.CollectInterval,
					"poll_interval", cfg.PollInterval,
					"timeout", llmWorkerTimeout,
				)
			}

			switch mode {
			case "sync":
				startSync()
			case "batch":
				startBatch(false)
			case "hybrid":
				startSync()
				startBatch(true)
			case "disabled":
				logger.Info("extraction worker disabled by config")
			default:
				logger.Error("invalid llm mode (expected sync, batch, hybrid, or disabled)", "mode", mode)
				os.Exit(1)
			}
		}
	}

	// Optional independent background embedding worker and realtime query leaf embedder.
	// Interactive search uses EMBEDDING_API_KEY (fallback LLM_API_KEY); background worker prefers EMBEDDING_WORKER_API_KEY.
	var queryEmbedder knowledge.FactEmbedder
	if embModel := strings.TrimSpace(os.Getenv("EMBEDDING_MODEL")); embModel != "" {
		embDims := int32(envInt("EMBEDDING_DIMS", llmclient.DefaultEmbeddingDims))
		svc.SetEmbeddingConfig(embModel, embDims)

		embBaseURL := strings.TrimSpace(os.Getenv("EMBEDDING_BASE_URL"))
		if embBaseURL == "" {
			embBaseURL = llmBaseURL
		}
		embInteractiveAPIKey := os.Getenv("EMBEDDING_API_KEY")
		if embInteractiveAPIKey == "" {
			embInteractiveAPIKey = llmAPIKey
		}
		embWorkerAPIKey := os.Getenv("EMBEDDING_WORKER_API_KEY")
		if embWorkerAPIKey == "" {
			embWorkerAPIKey = os.Getenv("EMBEDDING_API_KEY")
		}
		if embWorkerAPIKey == "" {
			embWorkerAPIKey = llmWorkerAPIKey
		}

		if embBaseURL == "" {
			logger.Warn("EMBEDDING_MODEL is set but neither EMBEDDING_BASE_URL nor LLM_BASE_URL is configured; embedding client disabled",
				"model", embModel,
			)
		} else {
			if enableAPI {
				queryEmbedder = llmclient.NewClient(llmclient.Config{
					BaseURL:    embBaseURL,
					APIKey:     embInteractiveAPIKey,
					Model:      embModel,
					HTTPClient: &http.Client{Timeout: llmInteractiveTimeout},
				})
			}
			if enableWorkers {
				embClient := llmclient.NewClient(llmclient.Config{
					BaseURL:    embBaseURL,
					APIKey:     embWorkerAPIKey,
					Model:      embModel,
					HTTPClient: &http.Client{Timeout: embWorkerTimeout},
				})
				embCfg := knowledge.EmbeddingWorkerConfig{
					Model:            embModel,
					Dims:             embDims,
					BatchSize:        int32(envInt("EMBEDDING_BATCH_SIZE", 32)),
					Concurrency:      envInt("EMBEDDING_CONCURRENCY", 1),
					PollInterval:     envDuration("EMBEDDING_POLL_INTERVAL", 2*time.Second),
					BackfillInterval: envDuration("EMBEDDING_BACKFILL_INTERVAL", 10*time.Minute),
				}
				embWorker := knowledge.NewEmbeddingWorker(svc, embClient, logger, embCfg)
				embWorker.SetMetrics(promMetrics)
				workerWG.Add(1)
				go func() {
					defer workerWG.Done()
					embWorker.Run(workerCtx)
				}()
				logger.Info("embedding worker enabled",
					"embedding_base_url", embBaseURL,
					"model", embCfg.Model,
					"dims", embCfg.Dims,
					"batch_size", embCfg.BatchSize,
					"concurrency", embCfg.Concurrency,
					"poll_interval", embCfg.PollInterval,
					"backfill_interval", embCfg.BackfillInterval,
					"timeout", embWorkerTimeout,
				)
			}
		}
	}

	if vectorSpace := strings.TrimSpace(os.Getenv("EMBEDDING_VECTOR_SPACE")); vectorSpace != "" {
		svc.SetVectorSpace(vectorSpace)
	}
	if enableAPI && (queryParser != nil || queryEmbedder != nil) {
		svc.SetSearchPipeline(queryParser, queryEmbedder)
		logger.Info("semantic query search pipeline configured",
			"query_parser_enabled", queryParser != nil,
			"query_embedder_enabled", queryEmbedder != nil,
		)
	}

	apiKeys := apiKeysFromEnv()
	readOnlyAPIKeys := readOnlyAPIKeysFromEnv()
	var srv *http.Server
	httpErrCh := make(chan error, 1)

	serveHTTP := enableAPI || !strings.EqualFold(httpAddr, "disabled")
	if serveHTTP {
		handler := httpapi.NewServerWithOptions(svc, httpapi.ServerOptions{
			APIKeys:         apiKeys,
			ReadOnlyAPIKeys: readOnlyAPIKeys,
			Metrics:         promMetrics,
			WorkerOnly:      !enableAPI,
			SearchOnly:      searchOnly,
		})
		srv = &http.Server{
			Addr:              httpAddr,
			Handler:           handler,
			ReadHeaderTimeout: 10 * time.Second,
			ReadTimeout:       httpReadTimeout,
			WriteTimeout:      httpWriteTimeout,
			IdleTimeout:       httpIdleTimeout,
		}
		go func() {
			logger.Info("knowledge http server listening",
				"addr", httpAddr,
				"role", role,
				"auth_enabled", len(apiKeys) > 0,
				"worker_only_http", !enableAPI,
			)
			if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
				httpErrCh <- err
			}
		}()
	} else {
		logger.Info("knowledge worker started without http listener", "role", role)
	}

	exitCode := 0
	select {
	case <-ctx.Done():
		logger.Info("shutdown signal received", "role", role, "timeout", shutdownTimeout)
	case err := <-httpErrCh:
		logger.Error("http server failed", "error", err)
		exitCode = 1
	}

	// Signal workers to stop and drain both HTTP server and background workers cleanly.
	cancelWorkers()
	shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer shutdownCancel()

	if srv != nil {
		if err := srv.Shutdown(shutdownCtx); err != nil {
			logger.Warn("http server graceful shutdown incomplete", "error", err)
			_ = srv.Close()
		}
	}

	workersDone := make(chan struct{})
	go func() {
		workerWG.Wait()
		close(workersDone)
	}()

	select {
	case <-workersDone:
		logger.Info("all background workers stopped cleanly")
	case <-shutdownCtx.Done():
		logger.Warn("timed out waiting for background workers to stop", "timeout", shutdownTimeout)
	}

	if exitCode != 0 {
		os.Exit(exitCode)
	}
}

func runMigrateCommand(logger *slog.Logger) int {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	results, err := migrate.Up(ctx, databaseURLFromEnv())
	if err != nil {
		logger.Error("migration failed", "error", err)
		return 1
	}
	for _, r := range results {
		if r != nil && r.Source != nil {
			logger.Info("applied migration", "version", r.Source.Version, "path", r.Source.Path, "duration", r.Duration)
		}
	}
	logger.Info("migrations complete", "applied", len(results))
	return 0
}

func runHealthcheckCommand() int {
	addr := httpAddrFromEnv()
	if strings.EqualFold(addr, "disabled") {
		return 0
	}
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		fmt.Fprintf(os.Stderr, "invalid HTTP_ADDR %q: %v\n", addr, err)
		return 1
	}
	if host == "" || host == "0.0.0.0" || host == "::" {
		host = "127.0.0.1"
	}
	target := fmt.Sprintf("http://%s/healthz", net.JoinHostPort(host, port))
	client := &http.Client{Timeout: 3 * time.Second}
	resp, err := client.Get(target)
	if err != nil {
		fmt.Fprintf(os.Stderr, "healthcheck request failed: %v\n", err)
		return 1
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		fmt.Fprintf(os.Stderr, "healthcheck returned status %d\n", resp.StatusCode)
		return 1
	}
	return 0
}

func databaseURLFromEnv() string {
	if dbURL := strings.TrimSpace(os.Getenv("DATABASE_URL")); dbURL != "" {
		return dbURL
	}
	return defaultDatabaseURL
}

func httpAddrFromEnv() string {
	if addr := strings.TrimSpace(os.Getenv("HTTP_ADDR")); addr != "" {
		return addr
	}
	return defaultHTTPAddr
}

func apiKeysFromEnv() []string {
	return splitKeysEnv("API_KEY", "API_KEYS")
}

func readOnlyAPIKeysFromEnv() []string {
	return splitKeysEnv("READONLY_API_KEY", "READONLY_API_KEYS")
}

func splitKeysEnv(names ...string) []string {
	var out []string
	seen := make(map[string]struct{})
	add := func(raw string) {
		for _, part := range strings.Split(raw, ",") {
			k := strings.TrimSpace(part)
			if k == "" {
				continue
			}
			if _, ok := seen[k]; ok {
				continue
			}
			seen[k] = struct{}{}
			out = append(out, k)
		}
	}
	for _, name := range names {
		add(os.Getenv(name))
	}
	return out
}

func envBool(key string, fallback bool) bool {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return fallback
	}
	v, err := strconv.ParseBool(raw)
	if err != nil {
		return fallback
	}
	return v
}

func envInt(key string, fallback int) int {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return fallback
	}
	v, err := strconv.Atoi(raw)
	if err != nil || v <= 0 {
		return fallback
	}
	return v
}

func envDuration(key string, fallback time.Duration) time.Duration {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return fallback
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		return fallback
	}
	return d
}
