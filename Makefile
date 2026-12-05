.DEFAULT_GOAL := infra-config

.PHONY: infra-config infra db up down infra-stop migrate sqlc build run test ccc-index ccc-doctor

export DATABASE_URL ?= postgres://knowledge:knowledge@127.0.0.1:55433/knowledge?sslmode=disable

infra-config:
	docker compose config --quiet
infra:
	docker compose up -d --build --wait db
db:
	docker compose up -d --build --wait db
up:
	docker compose up -d --build --wait
down:
	docker compose down
infra-stop:
	docker compose down
migrate:
	cd backend && go run ./cmd/knowledge migrate
sqlc:
	cd backend && go run github.com/sqlc-dev/sqlc/cmd/sqlc@v1.31.1 generate
build:
	cd backend && go build -o knowledge ./cmd/knowledge
run:
	cd backend && go run ./cmd/knowledge
test:
	cd backend && go test -p 1 ./...
ccc-index:
	ccc index
ccc-doctor:
	ccc doctor
