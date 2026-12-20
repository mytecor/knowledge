package knowledge

import (
	"math"
	"testing"

	"github.com/jackc/pgx/v5/pgtype"
	"github.com/mytecor/knowledge/backend/internal/db"
)

func TestImageRepresentativesDoNotChain(t *testing.T) {
	row := func(id string, angle float64) db.BatchImageInputsRow {
		v := make([]float32, 768)
		v[0], v[1] = float32(math.Cos(angle)), float32(math.Sin(angle))
		return db.BatchImageInputsRow{CustomID: id, Embedding: v, RevisionID: pgtype.Int8{Int64: 1, Valid: true}}
	}
	rows := []db.BatchImageInputsRow{row("a", 0), row("b", 0.08), row("c", 0.16), row("invalid", math.NaN()), row("different", math.Pi)}
	matches := imageRepresentatives(rows, .995, func(string, string) bool { return false })
	if len(matches) != 1 || matches["b"] != "a" {
		t.Fatalf("matches %v", matches)
	}
}
