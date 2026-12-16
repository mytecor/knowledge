package knowledge_test

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
)

func int64Ptr(v int64) *int64 { return &v }
func int32Ptr(v int32) *int32 { return &v }

func TestDeterministicFactsSupersededOnNewRevision(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// Revision 1: document-level deterministic facts (content_hash == "") + content-scoped fact.
	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apt-1",
		Source:         "relocateok",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "photo-1", Kind: knowledge.ContentKindImage, Role: "gallery", MediaRef: "media://p1"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{FactKey: "price_usd", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(600)},
			{FactKey: "bedrooms", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(2)},
			{FactKey: "district", FactType: knowledge.FactTypeString, ValueText: strPtr("son_tra")},
			{ContentHash: "photo-1", FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("ocean view")},
		},
	})
	if err != nil {
		t.Fatalf("ingest r1: %v", err)
	}

	snap1, err := svc.GetDocument(ctx, "apt-1", nil, false)
	if err != nil {
		t.Fatalf("get snap1: %v", err)
	}
	var bedroomsFactID int64
	for _, f := range snap1.Facts {
		if f.FactKey == "bedrooms" {
			bedroomsFactID = f.ID
		}
	}
	if bedroomsFactID == 0 {
		t.Fatalf("expected bedrooms fact in snap1")
	}

	// Revision 2: price changes 600->500, bedrooms stays 2, district removed, photo-1 kept.
	r2, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apt-1",
		Source:         "relocateok",
		SourceRevision: "r2",
		Contents: []knowledge.ContentInput{
			{ContentHash: "photo-1", Kind: knowledge.ContentKindImage, Role: "gallery", MediaRef: "media://p1"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{FactKey: "price_usd", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(500)},
			{FactKey: "bedrooms", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(2)},
		},
	})
	if err != nil {
		t.Fatalf("ingest r2: %v", err)
	}
	if len(r2.InvalidatedFactIDs) != 2 {
		t.Fatalf("expected 2 invalidated facts (old price + removed district), got %v", r2.InvalidatedFactIDs)
	}

	snap2, err := svc.GetDocument(ctx, "apt-1", nil, false)
	if err != nil {
		t.Fatalf("get snap2: %v", err)
	}

	byKey := map[string][]knowledge.FactView{}
	for _, f := range snap2.Facts {
		byKey[f.FactKey] = append(byKey[f.FactKey], f)
	}
	if len(byKey["price_usd"]) != 1 || *byKey["price_usd"][0].ValueNum != 500 {
		t.Fatalf("expected only price_usd=500 active, got %+v", byKey["price_usd"])
	}
	if len(byKey["district"]) != 0 {
		t.Fatalf("expected removed district to be closed, got %+v", byKey["district"])
	}
	if len(byKey["bedrooms"]) != 1 || byKey["bedrooms"][0].ID != bedroomsFactID {
		t.Fatalf("expected unchanged bedrooms fact to stay open with same ID %d, got %+v", bedroomsFactID, byKey["bedrooms"])
	}
	if len(byKey["feature"]) != 1 || *byKey["feature"][0].ValueText != "ocean view" {
		t.Fatalf("expected kept photo-1 content-scoped fact to remain active, got %+v", byKey["feature"])
	}
}

func TestDeleteAndReactivateDocumentRematerializesFacts(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// Register a json_rules profile and a photo extraction profile.
	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.json",
		Version:     1,
		ContentKind: "json",
		Active:      true,
		Config: json.RawMessage(`{
			"extractor": "json_rules",
			"sources": ["relocateok"],
			"rules": [
				{"path": "price", "fact_key": "price_usd", "fact_type": "number"}
			]
		}`),
	})
	if err != nil {
		t.Fatalf("upsert json profile: %v", err)
	}
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.photo",
		Version:     1,
		ContentKind: "image",
		Active:      true,
		Config: json.RawMessage(`{
			"extractor": "vlm",
			"sources": ["relocateok"],
			"roles": ["gallery"]
		}`),
	})
	if err != nil {
		t.Fatalf("upsert photo profile: %v", err)
	}

	contents := []knowledge.ContentInput{
		{ContentHash: "json-1", Kind: knowledge.ContentKindJSON, Role: "raw_card", JSONBody: json.RawMessage(`{"price": 750}`)},
		{ContentHash: "img-1", Kind: knowledge.ContentKindImage, Role: "gallery", MediaRef: "media://img1"},
	}
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apt-reborn",
		Source:         "relocateok",
		SourceRevision: "r1",
		Contents:       contents,
	})
	if err != nil {
		t.Fatalf("ingest r1: %v", err)
	}
	_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash:    "img-1",
		ProfileName:    "rentals.photo",
		ProfileVersion: 1,
		DocumentID:     "apt-reborn",
		Facts: []knowledge.FactInput{
			{FactKey: "style", FactType: knowledge.FactTypeStatement, ValueText: strPtr("minimalist bright")},
		},
	})
	if err != nil {
		t.Fatalf("apply photo extraction: %v", err)
	}

	// Soft-delete document -> all facts closed.
	if _, err := svc.DeleteDocument(ctx, "apt-reborn"); err != nil {
		t.Fatalf("delete document: %v", err)
	}
	delSnap, err := svc.GetDocument(ctx, "apt-reborn", nil, false)
	if err != nil {
		t.Fatalf("get deleted doc: %v", err)
	}
	if delSnap.DeletedAt == nil || len(delSnap.Facts) != 0 {
		t.Fatalf("expected deleted doc with 0 active facts, got deleted_at=%v facts=%d", delSnap.DeletedAt, len(delSnap.Facts))
	}

	// Idempotent replay of old r1 must NOT resurrect the deleted document.
	dupRes, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apt-reborn",
		Source:         "relocateok",
		SourceRevision: "r1",
		Contents:       contents,
	})
	if err != nil || !dupRes.Idempotent {
		t.Fatalf("expected idempotent r1, got res=%+v err=%v", dupRes, err)
	}
	stillDel, err := svc.GetDocument(ctx, "apt-reborn", nil, false)
	if err != nil || stillDel.DeletedAt == nil {
		t.Fatalf("idempotent replay should not undelete doc, got deleted_at=%v err=%v", stillDel.DeletedAt, err)
	}

	// Reactivate with a new revision r2 carrying the EXACT SAME content hashes.
	r2, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apt-reborn",
		Source:         "relocateok",
		SourceRevision: "r2",
		Contents:       contents,
	})
	if err != nil {
		t.Fatalf("reactivate r2: %v", err)
	}
	if len(r2.AddedHashes) != 2 || len(r2.KeptHashes) != 0 {
		t.Fatalf("expected all hashes treated as added on reactivation, got added=%v kept=%v", r2.AddedHashes, r2.KeptHashes)
	}
	if r2.ReusedFactCount != 2 {
		t.Fatalf("expected 2 reused cached facts (price_usd + style), got %d", r2.ReusedFactCount)
	}
	if r2.EnqueuedJobCount != 0 {
		t.Fatalf("expected 0 enqueued jobs since cached extractions exist, got %d", r2.EnqueuedJobCount)
	}

	reborn, err := svc.GetDocument(ctx, "apt-reborn", nil, false)
	if err != nil {
		t.Fatalf("get reborn doc: %v", err)
	}
	if reborn.DeletedAt != nil {
		t.Fatalf("expected deleted_at cleared after reactivation")
	}
	if len(reborn.Facts) != 2 {
		t.Fatalf("expected 2 active facts restored, got %+v", reborn.Facts)
	}
}

func TestMonotonicRevisionOrdering(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	t10 := time.Date(2026, 5, 1, 12, 0, 0, 0, time.UTC)
	t09 := t10.Add(-1 * time.Minute)
	t20 := t10.Add(5 * time.Minute)

	r1, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:      "doc-seq",
		Source:          "telegram",
		SourceRevision:  "msg-10",
		SourceSequence:  int64Ptr(10),
		SourceUpdatedAt: &t10,
		Contents:        []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "v10"}},
	})
	if err != nil || r1.RevisionNumber != 1 {
		t.Fatalf("ingest rev-1: res=%+v err=%v", r1, err)
	}

	// Out-of-order lower source_sequence -> ErrConflict.
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-seq",
		Source:         "telegram",
		SourceRevision: "msg-9",
		SourceSequence: int64Ptr(9),
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "v9"}},
	})
	if !errors.Is(err, knowledge.ErrConflict) {
		t.Fatalf("expected ErrConflict for stale source_sequence, got %v", err)
	}

	// Out-of-order earlier source_updated_at -> ErrConflict.
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:      "doc-seq",
		Source:          "telegram",
		SourceRevision:  "msg-old-ts",
		SourceUpdatedAt: &t09,
		Contents:        []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "v9"}},
	})
	if !errors.Is(err, knowledge.ErrConflict) {
		t.Fatalf("expected ErrConflict for stale source_updated_at, got %v", err)
	}

	// Mismatched expected_revision -> ErrConflict.
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:       "doc-seq",
		Source:           "telegram",
		SourceRevision:   "msg-20",
		ExpectedRevision: int32Ptr(2),
		Contents:         []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "v20"}},
	})
	if !errors.Is(err, knowledge.ErrConflict) {
		t.Fatalf("expected ErrConflict for wrong expected_revision, got %v", err)
	}

	// Valid newer revision with matching expected_revision=1 succeeds.
	r2, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:       "doc-seq",
		Source:           "telegram",
		SourceRevision:   "msg-20",
		SourceSequence:   int64Ptr(20),
		SourceUpdatedAt:  &t20,
		ExpectedRevision: int32Ptr(1),
		Contents:         []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "v20"}},
	})
	if err != nil || r2.RevisionNumber != 2 {
		t.Fatalf("ingest rev-2: res=%+v err=%v", r2, err)
	}

	// Replay of already-accepted older source_revision remains idempotent (not 409).
	r1Dup, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-seq",
		Source:         "telegram",
		SourceRevision: "msg-10",
		SourceSequence: int64Ptr(10),
	})
	if err != nil || !r1Dup.Idempotent || r1Dup.RevisionID != r1.RevisionID {
		t.Fatalf("expected idempotent replay of msg-10, got res=%+v err=%v", r1Dup, err)
	}

	// Delete document, then verify stale sequence cannot resurrect it.
	if _, err := svc.DeleteDocument(ctx, "doc-seq"); err != nil {
		t.Fatalf("delete doc-seq: %v", err)
	}
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-seq",
		Source:         "telegram",
		SourceRevision: "msg-15",
		SourceSequence: int64Ptr(15),
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "v15"}},
	})
	if !errors.Is(err, knowledge.ErrConflict) {
		t.Fatalf("expected stale sequence after delete to return ErrConflict, got %v", err)
	}
}

func TestProfileSelectorsSourcesRolesAndMimeTypes(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// RelocateOK-only JSON profile on role=raw_card.
	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "relocateok.json",
		Version:     1,
		ContentKind: "json",
		Active:      true,
		Config: json.RawMessage(`{
			"extractor": "json_rules",
			"sources": ["relocateok"],
			"roles": ["raw_card"],
			"rules": [
				{"path": "rent_usd", "fact_key": "price_usd", "fact_type": "number"}
			]
		}`),
	})
	if err != nil {
		t.Fatalf("upsert relocateok.json: %v", err)
	}

	// Telegram-only JSON profile on role=raw_card.
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "telegram.json",
		Version:     1,
		ContentKind: "json",
		Active:      true,
		Config: json.RawMessage(`{
			"extractor": "json_rules",
			"sources": ["telegram"],
			"roles": ["raw_card"],
			"rules": [
				{"path": "tg_price", "fact_key": "price_usd", "fact_type": "number"}
			]
		}`),
	})
	if err != nil {
		t.Fatalf("upsert telegram.json: %v", err)
	}

	// VLM photo profile scoped to relocateok+telegram, role=gallery, mime=image/jpeg.
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.photo",
		Version:     1,
		ContentKind: "image",
		Active:      true,
		Config: json.RawMessage(`{
			"extractor": "vlm",
			"sources": ["relocateok", "telegram"],
			"roles": ["gallery"],
			"mime_types": ["image/jpeg"]
		}`),
	})
	if err != nil {
		t.Fatalf("upsert rentals.photo: %v", err)
	}

	// Ingest relocateok doc with raw_card, gallery JPEG, avatar JPEG, and gallery PNG.
	rRel, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "rel-1",
		Source:         "relocateok",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "rel-json", Kind: knowledge.ContentKindJSON, Role: "raw_card", JSONBody: json.RawMessage(`{"rent_usd": 650, "tg_price": 999}`)},
			{ContentHash: "shared-photo", Kind: knowledge.ContentKindImage, Role: "gallery", MimeType: "image/jpeg", MediaRef: "https://example.com/1.jpg"},
			{ContentHash: "avatar-photo", Kind: knowledge.ContentKindImage, Role: "avatar", MimeType: "image/jpeg", MediaRef: "https://example.com/av.jpg"},
			{ContentHash: "png-photo", Kind: knowledge.ContentKindImage, Role: "gallery", MimeType: "image/png", MediaRef: "https://example.com/1.png"},
		},
	})
	if err != nil {
		t.Fatalf("ingest rel-1: %v", err)
	}
	// Only shared-photo (gallery + image/jpeg) should enqueue rentals.photo.
	if rRel.EnqueuedJobCount != 1 {
		t.Fatalf("expected exactly 1 enqueued job for rel-1, got %d", rRel.EnqueuedJobCount)
	}
	relSnap, err := svc.GetDocument(ctx, "rel-1", nil, false)
	if err != nil {
		t.Fatalf("get rel-1: %v", err)
	}
	if len(relSnap.Facts) != 1 || *relSnap.Facts[0].ValueNum != 650 {
		t.Fatalf("expected only relocateok.json fact (650), got %+v", relSnap.Facts)
	}

	// Ingest an unrelated source doc sharing the exact same photo hash.
	rOther, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "news-1",
		Source:         "news",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "shared-photo", Kind: knowledge.ContentKindImage, Role: "gallery", MimeType: "image/jpeg", MediaRef: "https://example.com/1.jpg"},
		},
	})
	if err != nil {
		t.Fatalf("ingest news-1: %v", err)
	}
	if rOther.EnqueuedJobCount != 0 {
		t.Fatalf("expected 0 enqueued jobs for unrelated source news-1, got %d", rOther.EnqueuedJobCount)
	}

	// Broadcast ApplyContentExtraction (DocumentID == "") for shared-photo under rentals.photo:
	// MUST materialize onto rel-1, NOT onto news-1!
	applyRes, err := svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash:    "shared-photo",
		ProfileName:    "rentals.photo",
		ProfileVersion: 1,
		Facts: []knowledge.FactInput{
			{FactKey: "style", FactType: knowledge.FactTypeStatement, ValueText: strPtr("warm wood")},
		},
	})
	if err != nil {
		t.Fatalf("broadcast apply: %v", err)
	}
	if applyRes.AppliedDocuments != 1 {
		t.Fatalf("expected broadcast apply to hit only rel-1 (1 doc), got %d", applyRes.AppliedDocuments)
	}

	newsSnap, err := svc.GetDocument(ctx, "news-1", nil, false)
	if err != nil {
		t.Fatalf("get news-1: %v", err)
	}
	if len(newsSnap.Facts) != 0 {
		t.Fatalf("expected news-1 to have 0 facts from rentals.photo, got %+v", newsSnap.Facts)
	}

	// Register v2 of rentals.photo with same selectors and run BackfillProfile:
	// MUST match ONLY rel-1's shared-photo (NOT avatar-photo, NOT png-photo, NOT news-1).
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.photo",
		Version:     2,
		ContentKind: "image",
		Active:      true,
		Config: json.RawMessage(`{
			"extractor": "vlm",
			"sources": ["relocateok", "telegram"],
			"roles": ["gallery"],
			"mime_types": ["image/jpeg"]
		}`),
	})
	if err != nil {
		t.Fatalf("upsert rentals.photo v2: %v", err)
	}
	bf, err := svc.BackfillProfile(ctx, "rentals.photo", 2, knowledge.BackfillProfileRequest{})
	if err != nil {
		t.Fatalf("backfill v2: %v", err)
	}
	if bf.MatchedTargets != 1 || bf.EnqueuedCount != 1 {
		t.Fatalf("expected backfill to match only 1 target (rel-1/shared-photo), got %+v", bf)
	}
}

func TestExternalFactsManualOverridesAndSuppressions(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// Ingest initial listing with deterministic bedrooms=1 and a photo.
	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apt-curate",
		Source:         "telegram",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "p-pool", Kind: knowledge.ContentKindImage, Role: "gallery", MediaRef: "media://pool"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{FactKey: "bedrooms", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(1)},
		},
	})
	if err != nil {
		t.Fatalf("ingest r1: %v", err)
	}
	_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash:    "p-pool",
		ProfileName:    "rentals.photo",
		ProfileVersion: 1,
		DocumentID:     "apt-curate",
		Facts: []knowledge.FactInput{
			{FactKey: "amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("swimming pool")},
			{FactKey: "amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("balcony")},
		},
	})
	if err != nil {
		t.Fatalf("apply photo facts: %v", err)
	}

	// 1. Async enrichment attaches district + street_name.
	enr1, err := svc.AssertDocumentFacts(ctx, knowledge.AssertDocumentFactsRequest{
		DocumentID: "apt-curate",
		Source:     "enricher",
		Facts: []knowledge.FactInput{
			{FactKey: "district", FactType: knowledge.FactTypeString, ValueText: strPtr("Son Tra")},
			{FactKey: "street_name", FactType: knowledge.FactTypeString, ValueText: strPtr("Vo Nguyen Giap")},
		},
	})
	if err != nil || len(enr1.AppliedFacts) != 2 {
		t.Fatalf("enricher assert 1: res=%+v err=%v", enr1, err)
	}

	// Enricher refines only district (replace_keys=["district"]), keeping street_name intact.
	enr2, err := svc.AssertDocumentFacts(ctx, knowledge.AssertDocumentFactsRequest{
		DocumentID:  "apt-curate",
		Source:      "enricher",
		ReplaceKeys: []string{"district"},
		Facts: []knowledge.FactInput{
			{FactKey: "district", FactType: knowledge.FactTypeString, ValueText: strPtr("Ngu Hanh Son")},
		},
	})
	if err != nil || len(enr2.InvalidatedFactIDs) != 1 {
		t.Fatalf("enricher replace district: res=%+v err=%v", enr2, err)
	}

	// 2. Manual override on bedrooms: 1 -> 2 (suppresses automated bedrooms updates).
	ovRes, err := svc.AssertDocumentFacts(ctx, knowledge.AssertDocumentFactsRequest{
		DocumentID: "apt-curate",
		Source:     "manual",
		Override:   true,
		Reason:     "verified with landlord",
		Facts: []knowledge.FactInput{
			{FactKey: "bedrooms", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(2)},
		},
	})
	if err != nil {
		t.Fatalf("manual override bedrooms: %v", err)
	}
	if len(ovRes.InvalidatedFactIDs) != 1 || len(ovRes.Suppressions) != 1 {
		t.Fatalf("expected 1 invalidated fact + 1 key suppression, got %+v", ovRes)
	}

	// New scraper revision r2 tries to set bedrooms=1 again; geocoder + manual bedrooms=2 MUST survive!
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apt-curate",
		Source:         "telegram",
		SourceRevision: "r2",
		Contents: []knowledge.ContentInput{
			{ContentHash: "p-pool", Kind: knowledge.ContentKindImage, Role: "gallery", MediaRef: "media://pool"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{FactKey: "bedrooms", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(1)},
		},
	})
	if err != nil {
		t.Fatalf("ingest r2: %v", err)
	}

	snapAfterR2, err := svc.GetDocument(ctx, "apt-curate", nil, false)
	if err != nil {
		t.Fatalf("get snapAfterR2: %v", err)
	}
	var poolFactID int64
	foundBedrooms2 := false
	foundBedrooms1 := false
	foundStreet := false
	foundNewDistrict := false
	for _, f := range snapAfterR2.Facts {
		switch f.FactKey {
		case "bedrooms":
			if f.ValueNum != nil && *f.ValueNum == 2 {
				foundBedrooms2 = true
			}
			if f.ValueNum != nil && *f.ValueNum == 1 {
				foundBedrooms1 = true
			}
		case "street_name":
			if f.ValueText != nil && *f.ValueText == "Vo Nguyen Giap" {
				foundStreet = true
			}
		case "district":
			if f.ValueText != nil && *f.ValueText == "Ngu Hanh Son" {
				foundNewDistrict = true
			}
		case "amenity":
			if f.ValueText != nil && *f.ValueText == "swimming pool" {
				poolFactID = f.ID
			}
		}
	}
	if !foundBedrooms2 || foundBedrooms1 || !foundStreet || !foundNewDistrict || poolFactID == 0 {
		t.Fatalf("unexpected facts after r2: bed2=%v bed1=%v street=%v district=%v poolID=%d facts=%+v",
			foundBedrooms2, foundBedrooms1, foundStreet, foundNewDistrict, poolFactID, snapAfterR2.Facts)
	}

	// 3. Value-level suppression by fact_id on false "swimming pool" fact.
	supRes, err := svc.SuppressDocumentFact(ctx, knowledge.SuppressFactRequest{
		DocumentID: "apt-curate",
		FactID:     &poolFactID,
		Reason:     "neighboring hotel pool, not building pool",
		CreatedBy:  "operator-1",
	})
	if err != nil || len(supRes.InvalidatedFactIDs) != 1 {
		t.Fatalf("suppress pool fact: res=%+v err=%v", supRes, err)
	}

	// Re-applying v2 extraction for p-pool must NOT revive "swimming pool" on apt-curate.
	_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash:    "p-pool",
		ProfileName:    "rentals.photo",
		ProfileVersion: 2,
		DocumentID:     "apt-curate",
		Facts: []knowledge.FactInput{
			{FactKey: "amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("swimming pool")},
			{FactKey: "amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("balcony")},
		},
	})
	if err != nil {
		t.Fatalf("apply v2 photo facts: %v", err)
	}

	snapSup, err := svc.GetDocument(ctx, "apt-curate", nil, false)
	if err != nil {
		t.Fatalf("get snapSup: %v", err)
	}
	hasPool, hasBalcony := false, false
	for _, f := range snapSup.Facts {
		if f.FactKey == "amenity" && f.ValueText != nil {
			if *f.ValueText == "swimming pool" {
				hasPool = true
			}
			if *f.ValueText == "balcony" {
				hasBalcony = true
			}
		}
	}
	if hasPool || !hasBalcony {
		t.Fatalf("expected pool suppressed and balcony active, got pool=%v balcony=%v", hasPool, hasBalcony)
	}

	// Another document reusing p-pool STILL receives "swimming pool" from content_facts cache.
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.photo",
		Version:     2,
		ContentKind: "image",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"vlm"}`),
	})
	if err != nil {
		t.Fatalf("upsert profile v2: %v", err)
	}
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apt-other",
		Source:         "telegram",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "p-pool", Kind: knowledge.ContentKindImage, Role: "gallery", MediaRef: "media://pool"},
		},
	})
	if err != nil {
		t.Fatalf("ingest apt-other: %v", err)
	}
	otherSnap, err := svc.GetDocument(ctx, "apt-other", nil, false)
	if err != nil {
		t.Fatalf("get apt-other: %v", err)
	}
	otherHasPool := false
	for _, f := range otherSnap.Facts {
		if f.FactKey == "amenity" && f.ValueText != nil && *f.ValueText == "swimming pool" {
			otherHasPool = true
		}
	}
	if !otherHasPool {
		t.Fatalf("expected apt-other to still materialize swimming pool from shared content cache")
	}

	// 4. Lift value suppression and verify extraction can materialize swimming pool again.
	lifted, err := svc.LiftDocumentFactSuppression(ctx, "apt-curate", supRes.Suppression.ID)
	if err != nil || lifted.Active || lifted.LiftedAt == nil {
		t.Fatalf("lift suppression: res=%+v err=%v", lifted, err)
	}
	_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash:    "p-pool",
		ProfileName:    "rentals.photo",
		ProfileVersion: 3,
		DocumentID:     "apt-curate",
		Facts: []knowledge.FactInput{
			{FactKey: "amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("swimming pool")},
		},
	})
	if err != nil {
		t.Fatalf("apply v3 photo facts: %v", err)
	}
	snapLifted, err := svc.GetDocument(ctx, "apt-curate", nil, false)
	if err != nil {
		t.Fatalf("get snapLifted: %v", err)
	}
	poolRestored := false
	for _, f := range snapLifted.Facts {
		if f.FactKey == "amenity" && f.ValueText != nil && *f.ValueText == "swimming pool" {
			poolRestored = true
		}
	}
	if !poolRestored {
		t.Fatalf("expected swimming pool restored after lifting suppression")
	}
}

func TestBatchGetDocumentsAndListDocumentsBootstrap(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	seed := []struct {
		id     string
		source string
		price  float64
		beds   float64
	}{
		{"doc-a", "relocateok", 500, 1},
		{"doc-b", "telegram", 700, 2},
		{"doc-c", "relocateok", 900, 3},
		{"doc-d", "chotot", 400, 1},
	}
	for _, s := range seed {
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     s.id,
			Source:         s.source,
			SourceRevision: "r1",
			Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "body " + s.id}},
			DeterministicFacts: []knowledge.FactInput{
				{FactKey: "price_usd", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(s.price)},
				{FactKey: "bedrooms", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(s.beds)},
			},
		})
		if err != nil {
			t.Fatalf("seed %s: %v", s.id, err)
		}
	}
	if _, err := svc.DeleteDocument(ctx, "doc-d"); err != nil {
		t.Fatalf("delete doc-d: %v", err)
	}

	// BatchGet preserves input order, reports missing_ids, and supports projection flags.
	batchRes, err := svc.BatchGetDocuments(ctx, knowledge.BatchGetDocumentsRequest{
		DocumentIDs:      []string{"doc-c", "doc-missing", "doc-a", "doc-c"},
		IncludeContents:  boolPtr(false),
		IncludeEvidences: boolPtr(false),
		FactKeys:         []string{"price_usd"},
	})
	if err != nil {
		t.Fatalf("batch get: %v", err)
	}
	if len(batchRes.Documents) != 2 || batchRes.Documents[0].DocumentID != "doc-c" || batchRes.Documents[1].DocumentID != "doc-a" {
		t.Fatalf("unexpected batch order: %+v", batchRes.Documents)
	}
	if len(batchRes.MissingIDs) != 1 || batchRes.MissingIDs[0] != "doc-missing" {
		t.Fatalf("unexpected missing_ids: %v", batchRes.MissingIDs)
	}
	if len(batchRes.Documents[0].Contents) != 0 {
		t.Fatalf("expected contents omitted when include_contents=false")
	}
	if len(batchRes.Documents[0].Facts) != 1 || batchRes.Documents[0].Facts[0].FactKey != "price_usd" || len(batchRes.Documents[0].Facts[0].Evidences) != 0 {
		t.Fatalf("expected only price_usd without evidences, got %+v", batchRes.Documents[0].Facts)
	}

	// Cursor pagination over ListDocuments across multiple sources + MVCC watermark.
	page1, err := svc.ListDocuments(ctx, knowledge.ListDocumentsFilter{
		Sources: []string{"relocateok", "telegram"},
		Limit:   2,
	})
	if err != nil {
		t.Fatalf("list page1: %v", err)
	}
	if !page1.HasMore || page1.NextCursor != "doc-b" || len(page1.Documents) != 2 {
		t.Fatalf("unexpected page1: %+v", page1)
	}
	if page1.SnapshotEventSeq <= 0 {
		t.Fatalf("expected positive snapshot_event_seq watermark, got %d", page1.SnapshotEventSeq)
	}

	page2, err := svc.ListDocuments(ctx, knowledge.ListDocumentsFilter{
		Sources: []string{"relocateok", "telegram"},
		AfterID: page1.NextCursor,
		Limit:   2,
	})
	if err != nil {
		t.Fatalf("list page2: %v", err)
	}
	if page2.HasMore || page2.NextCursor != "" || len(page2.Documents) != 1 || page2.Documents[0].DocumentID != "doc-c" {
		t.Fatalf("unexpected page2: %+v", page2)
	}

	// IncludeDeleted=true surfaces doc-d as well.
	allDocs, err := svc.ListDocuments(ctx, knowledge.ListDocumentsFilter{
		IncludeDeleted: true,
		Limit:          10,
	})
	if err != nil || len(allDocs.Documents) != 4 {
		t.Fatalf("expected 4 docs with include_deleted=true, got res=%+v err=%v", allDocs, err)
	}

	// Verify events after SnapshotEventSeq only include subsequent mutations.
	evBefore, err := svc.ListEvents(ctx, page1.SnapshotEventSeq, 10, "", "")
	if err != nil || len(evBefore.Events) != 0 {
		t.Fatalf("expected 0 events after watermark before new writes, got %+v err=%v", evBefore, err)
	}
	if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-e",
		Source:         "telegram",
		SourceRevision: "r1",
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "new"}},
	}); err != nil {
		t.Fatalf("ingest doc-e: %v", err)
	}
	evAfter, err := svc.ListEvents(ctx, page1.SnapshotEventSeq, 10, "", "")
	if err != nil || len(evAfter.Events) != 1 || evAfter.Events[0].DocumentID != "doc-e" {
		t.Fatalf("expected doc-e event after watermark, got %+v err=%v", evAfter, err)
	}
}
