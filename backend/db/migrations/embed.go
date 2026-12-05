package migrations

import "embed"

// FS holds all SQL migrations embedded into the knowledge binary.
//
//go:embed *.sql
var FS embed.FS
