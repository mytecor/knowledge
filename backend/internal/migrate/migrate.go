package migrate

import (
	"context"
	"database/sql"
	"fmt"

	_ "github.com/jackc/pgx/v5/stdlib"
	"github.com/pressly/goose/v3"
	"github.com/pressly/goose/v3/lock"

	"github.com/mytecor/knowledge/backend/db/migrations"
)

// Up applies all pending embedded SQL migrations against dbURL using a PostgreSQL
// session advisory lock so concurrent container startups do not race.
func Up(ctx context.Context, dbURL string) ([]*goose.MigrationResult, error) {
	conn, err := sql.Open("pgx", dbURL)
	if err != nil {
		return nil, fmt.Errorf("open postgres for migrations: %w", err)
	}
	defer conn.Close()

	if err := conn.PingContext(ctx); err != nil {
		return nil, fmt.Errorf("ping postgres for migrations: %w", err)
	}

	locker, err := lock.NewPostgresSessionLocker()
	if err != nil {
		return nil, fmt.Errorf("create postgres migration locker: %w", err)
	}

	provider, err := goose.NewProvider(
		goose.DialectPostgres,
		conn,
		migrations.FS,
		goose.WithSessionLocker(locker),
	)
	if err != nil {
		return nil, fmt.Errorf("create goose provider: %w", err)
	}

	results, err := provider.Up(ctx)
	if err != nil {
		return nil, fmt.Errorf("apply migrations: %w", err)
	}
	return results, nil
}
