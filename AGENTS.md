# Repository workflow

- Use `ccc search` for conceptual code searches and `rg` for exact symbols and filenames. Run `ccc index` at the start of a session and after substantial edits. Track project settings and keep index databases ignored.
- Use `make ccc-doctor` to diagnose the local embedding endpoint. If a daemon inherited an unavailable proxy, restart it with `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost ccc daemon restart`, then retry. Preserve the user's global embedding model and keep credentials out of Git.
- Keep the target service boundaries in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Domain-specific fields belong to extraction profiles, and product policy belongs to dataset services.
- Edit migrations and queries under `backend/db/`. Run `make sqlc` after changing application SQL queries. Edit the SQL sources when changing generated Go code.
- Keep credentials, source payloads, downloaded media, and local data out of Git. Preserve unrelated local edits.
