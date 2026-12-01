FROM postgres:17.7-bookworm
ARG PGVECTOR_VERSION=0.8.1
RUN apt-get update && apt-get install -y --no-install-recommends \
    postgresql-17-postgis-3 postgresql-17-postgis-3-scripts \
    build-essential postgresql-server-dev-17 ca-certificates curl \
    && curl -fsSL https://github.com/pgvector/pgvector/archive/refs/tags/v${PGVECTOR_VERSION}.tar.gz | tar xz -C /tmp \
    && make -C /tmp/pgvector-${PGVECTOR_VERSION} OPTFLAGS='' \
    && make -C /tmp/pgvector-${PGVECTOR_VERSION} install \
    && rm -rf /tmp/pgvector-* /var/lib/apt/lists/*
