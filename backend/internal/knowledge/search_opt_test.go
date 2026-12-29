package knowledge

import (
	"testing"
)

func TestNormalizeCondition(t *testing.T) {
	// Nested AND flattening + leaf deduplication.
	c := &Condition{
		And: []*Condition{
			{FactKey: "bedrooms", Op: "eq", Value: 2},
			{And: []*Condition{
				{FactKey: "bedrooms", Op: "eq", Value: 2},
				{FactKey: "price", Op: "lte", Value: 700, Unit: "USD"},
			}},
		},
	}
	norm := normalizeCondition(c, NotModeKleene)
	if len(norm.And) != 2 {
		t.Fatalf("expected 2 flattened deduplicated AND children, got %d: %+v", len(norm.And), norm)
	}

	// Single-child unwrap.
	single := normalizeCondition(&Condition{Or: []*Condition{{FactKey: "a", Op: "eq", Value: "x"}}}, NotModeKleene)
	if single.FactKey != "a" || len(single.Or) != 0 {
		t.Fatalf("expected unwrapped leaf, got %+v", single)
	}

	// Double NOT elimination in Kleene mode, preserved in exclude mode.
	dblNot := &Condition{Not: &Condition{Not: &Condition{FactKey: "pool", Op: "eq", Value: true}}}
	kNorm := normalizeCondition(dblNot, NotModeKleene)
	if kNorm.FactKey != "pool" || kNorm.Not != nil {
		t.Fatalf("expected NOT(NOT(A)) -> A in kleene mode, got %+v", kNorm)
	}
	eNorm := normalizeCondition(dblNot, NotModeExclude)
	if eNorm.Not == nil || eNorm.Not.Not == nil {
		t.Fatalf("expected NOT(NOT(A)) preserved in exclude mode, got %+v", eNorm)
	}
}

func TestCombineAndSetsExactFilterIntersection(t *testing.T) {
	big := evalSet{
		docs: map[string]evalOutcome{
			"d1": {state: MatchMatched, score: 0.9, positiveMatches: 1},
			"d2": {state: MatchMatched, score: 0.8, positiveMatches: 1},
			"d3": {state: MatchUnknown, score: 0.5, positiveMatches: 1},
			"d4": {state: MatchNotMatched},
		},
		defaultState: MatchUnknown,
	}
	small := evalSet{
		docs: map[string]evalOutcome{
			"d2": {state: MatchMatched, score: 0.6, positiveMatches: 1},
			"d3": {state: MatchMatched, score: 0.7, positiveMatches: 1},
		},
		defaultState: MatchUnknown,
	}
	excl := evalSet{
		docs: map[string]evalOutcome{
			"d1": {state: MatchNotMatched},
		},
		defaultState: MatchMatched,
	}

	got := combineAndSets([]evalSet{big, small, excl}, true, true)
	if len(got.docs) != 1 {
		t.Fatalf("expected 1 exact match, got %d: %+v", len(got.docs), got.docs)
	}
	d2, ok := got.docs["d2"]
	if !ok || d2.state != MatchMatched || d2.positiveMatches != 2 {
		t.Fatalf("unexpected d2 outcome: %+v", d2)
	}
	if d2.score < 0.69 || d2.score > 0.71 {
		t.Fatalf("expected average score ~0.70, got %v", d2.score)
	}
}
