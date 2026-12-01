.DEFAULT_GOAL := infra-config

.PHONY: infra-config infra db infra-stop migrate sqlc run test ccc-index ccc-doctor

export DATABASE_URL ?= postgres://knowledge:knowledge@127.0.0.1:55433/knowledge?sslmode=disable

infra-config:
	docker compose config --quiet
infra:
	docker compose up -d --build --wait db
db:
	docker compose up -d --build --wait db
infra-stop:
	docker compose down
migrate:
	cd backend && GOOSE_DRIVER=postgres GOOSE_MIGRATION_DIR=db/migrations GOOSE_DBSTRING="$$DATABASE_URL" go run github.com/pressly/goose/v3/cmd/goose@v3.28.0 up
sqlc:
	cd backend && go run github.com/sqlc-dev/sqlc/cmd/sqlc@v1.31.1 generate
run:
	cd backend && go run ./cmd/knowledge
test:
	cd backend && go test -p 1 ./...
ccc-index:
	ccc index
ccc-doctor:
	ccc doctor
