FROM golang:1.27-bookworm AS builder

WORKDIR /src/backend

COPY backend/go.mod backend/go.sum ./
RUN go mod download

COPY backend/ ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/knowledge ./cmd/knowledge

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home /nonexistent --shell /usr/sbin/nologin knowledge

COPY --from=builder /out/knowledge /usr/local/bin/knowledge

USER knowledge
EXPOSE 8080

ENV HTTP_ADDR=0.0.0.0:8080

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=5 \
    CMD ["/usr/local/bin/knowledge", "healthcheck"]

ENTRYPOINT ["/usr/local/bin/knowledge"]
