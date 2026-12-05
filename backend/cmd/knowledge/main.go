package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"knowledge/backend/internal/httpapi"
	"knowledge/backend/internal/knowledge"
	"knowledge/backend/internal/llmclient"
)

func main() {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))

	defaultMode := strings.ToLower(strings.TrimSpace(os.Getenv("LLM_MODE")))
	if defaultMode == "" {
		defaultMode = "sync"
	}
	llmModeFlag := flag.String("llm-mode", defaultMode, "extraction worker mode: sync | batch | hybrid | disabled")
	flag.Parse()

	dbURL := strings.TrimSpace(os.Getenv("DATABASE_URL"))
	if dbURL == "" {
		dbURL = "postgres://knowledge:knowledge@127.0.0.1:55433/knowledge?sslmode=disable"
	}
	httpAddr := strings.TrimSpace(os.Getenv("HTTP_ADDR"))
	if httpAddr == "" {
		httpAddr = "127.0.0.1:8080"
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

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

	// Optional background extraction worker(s) and realtime GLiNER query parser when LLM_BASE_URL is configured.
	// Interactive search uses LLM_API_KEY; background workers prefer LLM_WORKER_API_KEY when set.
	llmBaseURL := strings.TrimSpace(os.Getenv("LLM_BASE_URL"))
	llmAPIKey := os.Getenv("LLM_API_KEY")
	llmWorkerAPIKey := os.Getenv("LLM_WORKER_API_KEY")
	if llmWorkerAPIKey == "" {
		llmWorkerAPIKey = llmAPIKey
	}
	var queryParser knowledge.QueryParser
	if llmBaseURL != "" {
		mode := strings.ToLower(strings.TrimSpace(*llmModeFlag))
		workerClient := llmclient.NewClient(llmclient.Config{
			BaseURL: llmBaseURL,
			APIKey:  llmWorkerAPIKey,
			Model:   os.Getenv("LLM_MODEL"),
		})

		queryParserModel := strings.TrimSpace(os.Getenv("SEARCH_GLINER_MODEL"))
		if queryParserModel == "" {
			queryParserModel = strings.TrimSpace(os.Getenv("LLM_MODEL"))
		}
		queryParserClient := llmclient.NewClient(llmclient.Config{
			BaseURL:    llmBaseURL,
			APIKey:     llmAPIKey,
			Model:      queryParserModel,
			HTTPClient: &http.Client{Timeout: 30 * time.Second},
		})
		queryParser = knowledge.NewGLiNERQueryParser(queryParserClient, envFloat("SEARCH_GLINER_THRESHOLD", 0.25))

		startSync := func() {
			concurrency := envInt("LLM_SYNC_CONCURRENCY", 1)
			worker := knowledge.NewExtractionWorker(svc, workerClient, logger)
			worker.SetConcurrency(concurrency)
			go worker.Run(ctx)
			logger.Info("sync extraction worker enabled",
				"llm_base_url", llmBaseURL,
				"concurrency", concurrency,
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
			go worker.Run(ctx)
			logger.Info("batch extraction worker enabled",
				"llm_base_url", llmBaseURL,
				"min_batch_size", cfg.MinBatchSize,
				"max_batch_size", cfg.MaxBatchSize,
				"max_batch_wait", cfg.MaxBatchWait,
				"max_open_batches", cfg.MaxOpenBatches,
				"only_explicit_batch", cfg.OnlyExplicitBatch,
				"collect_interval", cfg.CollectInterval,
				"poll_interval", cfg.PollInterval,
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
			logger.Warn("EMBEDDING_MODEL is set but neither EMBEDDING_BASE_URL nor LLM_BASE_URL is configured; embedding worker disabled",
				"model", embModel,
			)
		} else {
			embClient := llmclient.NewClient(llmclient.Config{
				BaseURL:    embBaseURL,
				APIKey:     embWorkerAPIKey,
				Model:      embModel,
				HTTPClient: &http.Client{Timeout: 5 * time.Minute},
			})
			queryEmbedder = llmclient.NewClient(llmclient.Config{
				BaseURL:    embBaseURL,
				APIKey:     embInteractiveAPIKey,
				Model:      embModel,
				HTTPClient: &http.Client{Timeout: 30 * time.Second},
			})
			embCfg := knowledge.EmbeddingWorkerConfig{
				Model:        embModel,
				Dims:         embDims,
				BatchSize:    int32(envInt("EMBEDDING_BATCH_SIZE", 32)),
				PollInterval: envDuration("EMBEDDING_POLL_INTERVAL", 2*time.Second),
			}
			embWorker := knowledge.NewEmbeddingWorker(svc, embClient, logger, embCfg)
			go embWorker.Run(ctx)
			logger.Info("embedding worker enabled",
				"embedding_base_url", embBaseURL,
				"model", embCfg.Model,
				"dims", embCfg.Dims,
				"batch_size", embCfg.BatchSize,
				"poll_interval", embCfg.PollInterval,
			)
		}
	}
	if queryParser != nil || queryEmbedder != nil {
		if gp, ok := queryParser.(*knowledge.GLiNERQueryParser); ok && queryEmbedder != nil {
			embModel := strings.TrimSpace(os.Getenv("EMBEDDING_MODEL"))
			embDims := envInt("EMBEDDING_DIMS", llmclient.DefaultEmbeddingDims)
			gp.SetOperatorClassifier(knowledge.NewSemanticOperatorClassifier(queryEmbedder, embModel, embDims))
		}
		svc.SetSearchPipeline(queryParser, queryEmbedder)
		logger.Info("semantic query search pipeline configured",
			"query_parser_enabled", queryParser != nil,
			"query_embedder_enabled", queryEmbedder != nil,
		)
	}

	srv := &http.Server{
		Addr:              httpAddr,
		Handler:           httpapi.NewServer(svc),
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()

	logger.Info("knowledge api listening", "addr", httpAddr)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		logger.Error("http server failed", "error", err)
		os.Exit(1)
	}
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

func envFloat(key string, fallback float64) float64 {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return fallback
	}
	v, err := strconv.ParseFloat(raw, 64)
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
