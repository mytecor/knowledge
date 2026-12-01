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
	llmModeFlag := flag.String("llm-mode", defaultMode, "extraction worker mode: sync | batch | disabled")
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

	// Optional background extraction worker when LLM_BASE_URL is configured.
	if baseURL := strings.TrimSpace(os.Getenv("LLM_BASE_URL")); baseURL != "" {
		mode := strings.ToLower(strings.TrimSpace(*llmModeFlag))
		client := llmclient.NewClient(llmclient.Config{
			BaseURL: baseURL,
			APIKey:  os.Getenv("LLM_API_KEY"),
			Model:   os.Getenv("LLM_MODEL"),
		})
		switch mode {
		case "sync":
			worker := knowledge.NewExtractionWorker(svc, client, logger)
			go worker.Run(ctx)
			logger.Info("sync extraction worker enabled", "llm_base_url", baseURL)
		case "batch":
			cfg := knowledge.BatchWorkerConfig{
				MaxBatchSize:    int32(envInt("LLM_BATCH_SIZE", 100)),
				CollectInterval: envDuration("LLM_BATCH_COLLECT_INTERVAL", 15*time.Second),
				PollInterval:    envDuration("LLM_BATCH_POLL_INTERVAL", 10*time.Second),
			}
			worker := knowledge.NewBatchExtractionWorker(svc, client, logger, cfg)
			go worker.Run(ctx)
			logger.Info("batch extraction worker enabled",
				"llm_base_url", baseURL,
				"max_batch_size", cfg.MaxBatchSize,
				"collect_interval", cfg.CollectInterval,
				"poll_interval", cfg.PollInterval,
			)
		case "disabled":
			logger.Info("extraction worker disabled by config")
		default:
			logger.Error("invalid llm mode (expected sync, batch, or disabled)", "mode", mode)
			os.Exit(1)
		}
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
