package knowledge_test

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/jackc/pgx/v5/pgtype"
	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

const strictConfig = `{
 "extractor":"llm","model":"standard","strict_fact_specs":true,
 "require_verbatim_excerpt":true,"require_english_values":true,
 "allowed_scopes":["unit","offer","nearby"],
 "fact_specs":[
  {"key":"amount","fact_type":"number","scope":"offer","units":[
   {"unit":"cash","min":10000,"max":100000000,"integer":true,"aliases":[{"from":"million","scale":1000000}]},
   {"unit":"months","min":1,"max":12,"aliases":[{"from":"month"}]}]},
  {"key":"time","fact_type":"number","scope":"nearby","units":[{"unit":"minutes","min":1,"max":60},{"unit":"m","min":1,"max":10000,"aliases":[{"from":"km","scale":1000}]}]},
  {"key":"count","fact_type":"number","min":1,"max":10,"integer":true,"enum":["many"]},
  {"key":"status","fact_type":"string","enum":["now","later"],"date_key":"start_date","value_aliases":{"today":"now"}},
  {"key":"policy","fact_type":"string","enum":["allowed","prohibited"],"negative_values":["prohibited"],"excerpt_pattern":"(?i)animals"},
  {"key":"feature","fact_type":"string"}
 ]
}`

func strictProfile(t *testing.T) knowledge.ProfileConfig {
	t.Helper()
	cfg, err := knowledge.ParseProfileConfig(json.RawMessage(strictConfig))
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestStrictSpecsSchema(t *testing.T) {
	cfg := strictProfile(t)
	body, skip, err := knowledge.BuildExtractionRequestBody(t.Context(), cfg, "", db.Content{TextBody: pgtype.Text{String: "x", Valid: true}}, nil)
	if err != nil || skip || body["model"] != "standard" {
		t.Fatalf("request: %v skip=%v", err, skip)
	}
	schema := body["response_format"].(map[string]any)["json_schema"].(map[string]any)["schema"].(map[string]any)
	item := schema["properties"].(map[string]any)["facts"].(map[string]any)["items"].(map[string]any)
	props := item["properties"].(map[string]any)
	for _, field := range []string{"scope", "polarity", "confidence", "excerpt", "fact_key"} {
		if !slices.Contains(item["required"].([]string), field) {
			t.Errorf("optional %s", field)
		}
	}
	if props["fact_type"] != nil || props["value_json"] != nil {
		t.Fatal("redundant type or JSON field")
	}
	keys := props["fact_key"].(map[string]any)["enum"].([]string)
	if len(keys) != len(cfg.FactSpecs) || slices.Contains(keys, "start_date") {
		t.Fatalf("model keys: %v", keys)
	}
	for _, tc := range [][2]string{
		{`"month"`, `"million"`}, {`"cash"`, `"months"`}, {`"count"`, `"amount"`}, {`"start_date"`, `"feature"`},
		{`"(?i)animals"`, `"["`}, {`"require_verbatim_excerpt":true`, `"require_verbatim_excerpt":false`},
	} {
		if _, err := knowledge.ParseProfileConfig([]byte(strings.Replace(strictConfig, tc[0], tc[1], 1))); err == nil {
			t.Errorf("accepted %v", tc)
		}
	}
}

func TestStrictSpecsDimensionsAndStates(t *testing.T) {
	cfg := strictProfile(t)
	const source = "8.2-10 million; 1 month; 5 minutes; 1.2km; today; 29/02; 2027-01-04; NO animals; 3"
	const raw = `{"facts":[
 {"fact_key":"amount","scope":"unit","polarity":"positive","value_num":8.2,"value_num_max":10,"value_unit":"million","confidence":0.95,"excerpt":"8.2-10 million"},
 {"fact_key":"amount","scope":"offer","polarity":"positive","value_num":1,"value_unit":"month","confidence":0.9,"excerpt":"1 month"},
 {"fact_key":"time","scope":"nearby","polarity":"positive","value_num":5,"value_unit":"minutes","confidence":0.8,"excerpt":"5 minutes"},
 {"fact_key":"time","scope":"nearby","polarity":"positive","value_num":1.2,"value_unit":"km","confidence":0.85,"excerpt":"1.2km"},
 {"fact_key":"status","scope":"offer","polarity":"positive","value_text":"status | today","confidence":0.7,"excerpt":"today"},
 {"fact_key":"status","scope":"offer","polarity":"positive","value_text":"now","confidence":0.99,"excerpt":"today"},
 {"fact_key":"status","scope":"offer","polarity":"positive","value_text":"--02-29","confidence":0.9,"excerpt":"29/02"},
 {"fact_key":"status","scope":"offer","polarity":"positive","value_text":"2027-01-04","confidence":0.9,"excerpt":"2027-01-04"},
 {"fact_key":"policy","scope":"offer","polarity":"positive","value_text":"prohibited","confidence":0.9,"excerpt":"NO animals"},
 {"fact_key":"count","scope":"unit","polarity":"positive","value_num":3,"value_unit":"items","confidence":0.9,"excerpt":"3"}
 ]}`
	fs, err := knowledge.ParseProfileOutput(cfg, raw, source)
	if err != nil || len(fs) != 9 {
		t.Fatalf("result: %+v %v", fs, err)
	}
	for i, v := range []float64{8200000, 1, 5, 1200} {
		if fs[i].FactType != "number" || *fs[i].ValueNum != v || *fs[i].ValueUnit != []string{"cash", "months", "minutes", "m"}[i] || fs[i].ValueText != nil {
			t.Errorf("numeric %d: %+v", i, fs[i])
		}
	}
	if *fs[0].ValueNumMax != 10000000 || fs[0].Scope != "offer" || fs[8].ValueUnit != nil {
		t.Errorf("wrong range, scope or count")
	}
	if *fs[4].ValueText != "now" || fs[4].Confidence != 0.99 || fs[4].FactType != "string" || fs[5].FactKey != "start_date" || *fs[5].ValueText != "--02-29" || *fs[6].ValueText != "2027-01-04" || fs[7].Polarity != "negative" {
		t.Errorf("wrong enum, date or polarity: %+v", fs[4:])
	}
	if got := knowledge.FormatFactForEmbedding(fs[4].FactType, fs[4].FactKey, *fs[4].ValueText); got != "status: now" {
		t.Errorf("lost subject %q", got)
	}
}

func TestStrictSpecsRejectInvalidWithoutCachingEmpty(t *testing.T) {
	cfg := strictProfile(t)
	for _, bad := range []string{
		`"fact_key":"amount","value_num":31,"value_unit":"cash"`,
		`"fact_key":"amount","value_num":5000000,"value_unit":"months"`,
		`"fact_key":"amount","value_num":1,"value_num_max":15,"value_unit":"months"`,
		`"fact_key":"amount","value_num":2,"value_num_max":1,"value_unit":"months"`,
		`"fact_key":"amount","value_num":500000`, `"fact_key":"amount","value_num":2,"value_unit":"hours"`,
		`"fact_key":"missing","value_text":"now"`, `"fact_key":"count","value_num":1.5`,
		`"fact_key":"count","value_num":2,"value_text":"many"`, `"fact_key":"status","value_text":"--02-30"`,
		`"fact_key":"status","value_text":"2028-02-28"`, `"fact_key":"status","value_text":"--01-07"`,
		`"fact_key":"policy","value_text":"allowed"`, `"fact_key":"feature","value_text":"feature"`,
		`"fact_key":"feature","value_text":"чужое"`, `"fact_key":"feature","value_text":"other | detail"`,
	} {
		raw := fmt.Sprintf(`{"facts":[{%s,"confidence":0.9,"scope":"unit","polarity":"positive","excerpt":"28/02"}]}`, bad)
		if _, err := knowledge.ParseProfileOutput(cfg, raw, "28/02"); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
	for _, bad := range []string{`{}`, `{"facts":null}`, `{"facts":[{"fact_key":"feature","scope":"unit","polarity":"positive","excerpt":"x","value_text":"present"}]}`, `{"facts":[{"fact_key":"feature","scope":"unit","polarity":"positive","excerpt":"fabricated","value_text":"present","confidence":0.9}]}`} {
		if _, err := knowledge.ParseProfileOutput(cfg, bad, "x"); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
	if fs, err := knowledge.ParseProfileOutput(cfg, `{"facts":[]}`, "x"); err != nil || len(fs) != 0 {
		t.Fatalf("empty: %v %v", fs, err)
	}
}

type typedBatchClient struct {
	stage3FakeBatchClient
	submitted bool
}

func (c *typedBatchClient) GetBatch(ctx context.Context, id string) (llmclient.BatchStatus, error) {
	if !c.submitted {
		c.submitted = true
		return c.stage3FakeBatchClient.GetBatch(ctx, id)
	}
	return llmclient.BatchStatus{ID: id, Status: "completed", OutputFileID: "out"}, nil
}

const strictResponse = `{"facts":[
 {"fact_key":"amount","value_num":1,"value_unit":"million","scope":"offer","polarity":"positive","confidence":0.85,"excerpt":"1 million"},
 {"fact_key":"time","value_num":7,"value_unit":"minutes","scope":"nearby","polarity":"positive","confidence":0.9,"excerpt":"fabricated"}
]}`

func (*typedBatchClient) DownloadBatchOutput(context.Context, string) ([]llmclient.BatchOutputLine, error) {
	return []llmclient.BatchOutputLine{{CustomID: "1", StatusCode: 200, Content: strictResponse}}, nil
}

func TestStrictSpecsBatchAndSync(t *testing.T) {
	for _, mode := range []string{"batch", "sync"} {
		t.Run(mode, func(t *testing.T) {
			ctx := t.Context()
			svc, _ := openTestService(t)
			cfg := strictProfile(t)
			cfg.ExecutionMode = mode
			raw, err := json.Marshal(cfg)
			if err != nil {
				t.Fatal(err)
			}
			_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{Name: "strict", Version: 2, ContentKind: "text", Active: true, Config: raw})
			if err != nil {
				t.Fatal(err)
			}
			_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{DocumentID: "d", SourceRevision: "r", Contents: []knowledge.ContentInput{{Kind: "text", ContentHash: "c", TextBody: "1 million"}}})
			if err != nil {
				t.Fatal(err)
			}
			_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{ContentHash: "c", ProfileName: "strict", ProfileVersion: 1, Facts: []knowledge.FactInput{
				{FactKey: "amount", FactType: "number", ValueNum: numPtr(1000000), ValueUnit: strPtr("cash"), ValueText: strPtr("amount | 1 million"), Scope: "offer", Confidence: 1},
			}})
			if err != nil {
				t.Fatal(err)
			}
			if mode == "batch" {
				w := knowledge.NewBatchExtractionWorker(svc, &typedBatchClient{}, nil, knowledge.BatchWorkerConfig{})
				if n, err := w.CollectOnce(ctx); n != 1 || err != nil {
					t.Fatalf("collect: %d %v", n, err)
				}
				if n, err := w.PollOnce(ctx); n != 1 || err != nil {
					t.Fatalf("poll: %d %v", n, err)
				}
			} else {
				w := knowledge.NewExtractionWorker(svc, &stage3FakeChatExtractor{responseJSON: strictResponse}, nil)
				if ok, err := w.ProcessOne(ctx); !ok || err != nil {
					t.Fatalf("sync: %v %v", ok, err)
				}
			}
			doc, err := svc.GetDocument(ctx, "d", nil, false)
			if err != nil {
				t.Fatal(err)
			}
			if len(doc.Facts) != 1 || doc.Facts[0].ValueText != nil || *doc.Facts[0].ValueNum != 1000000 || doc.Facts[0].Confidence != 0.85 {
				t.Fatalf("active facts: %+v", doc.Facts)
			}
		})
	}
}

func TestReplacedProfileKeepsIndependentSupport(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := t.Context()
	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{DocumentID: "d", SourceRevision: "r", Contents: []knowledge.ContentInput{{Kind: "text", ContentHash: "c", TextBody: "balcony"}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		profile    string
		version    int32
		confidence float64
	}{{"first", 1, 0.7}, {"second", 1, 0.98}, {"first", 2, 0.8}} {
		_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{ContentHash: "c", ProfileName: tc.profile, ProfileVersion: tc.version, Facts: []knowledge.FactInput{{FactKey: "feature", FactType: "string", ValueText: strPtr("balcony"), Scope: "unit", Confidence: tc.confidence}}})
		if err != nil {
			t.Fatal(err)
		}
	}
	doc, err := svc.GetDocument(ctx, "d", nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(doc.Facts) != 1 || doc.Facts[0].Confidence != 0.98 {
		t.Fatalf("lost corroboration: %+v", doc.Facts)
	}
}

func TestStrictQuoteAlignmentAndConflictingAmounts(t *testing.T) {
	cfg := strictProfile(t)
	cfg.FactSpecs[0].UniquePerUnit = true
	const raw = `{"facts":[
 {"fact_key":"amount","value_num":1,"value_unit":"million","scope":"offer","polarity":"positive","confidence":0.95,"excerpt":"Price: 1 million"},
 {"fact_key":"amount","value_num":2,"value_unit":"month","scope":"offer","polarity":"positive","confidence":0.99,"excerpt":"2 months"},
 {"fact_key":"amount","value_num":3,"value_unit":"million","scope":"offer","polarity":"positive","confidence":0.95,"excerpt":"Price: 3 million"}
 ]}`
	source := "Price: **1  million**\n2 months"
	got, err := knowledge.ParseProfileOutput(cfg, raw, source)
	if err != nil || len(got) != 2 || got[0].Excerpt != "Price: **1  million**" || !strings.Contains(source, got[0].Excerpt) {
		t.Fatalf("lost verbatim evidence: %+v %v", got, err)
	}
	got, err = knowledge.ParseProfileOutput(cfg, raw, source+"\nPrice: 3 million")
	if err != nil || len(got) != 1 || *got[0].ValueUnit != "months" {
		t.Fatalf("expected only independent unit, got %+v %v", got, err)
	}
	for _, s := range []string{"Price:  **1.5 million**", "Price:  1 very large million", "Price:  1 million and Price:   1 million"} {
		if _, err := knowledge.ParseProfileOutput(cfg, raw, s); err == nil {
			t.Fatalf("accepted edited or ambiguous evidence %q", s)
		}
	}
}

func TestStrictStyledExcerptKeepsOriginalAndRetryIsLocal(t *testing.T) {
	cfg := strictProfile(t)
	cfg.UserPrompt = "base"
	cfg.RetryUserPrompt = "check support"
	if cfg.ForAttempt(2).UserPrompt != "base\n\ncheck support" || cfg.ForAttempt(1).UserPrompt != "base" {
		t.Fatal("recovery prompt leaked across attempts")
	}
	const reply = `{"facts":[{"fact_key":"feature","scope":"unit","polarity":"positive","value_text":"full","confidence":0.95,"excerpt":"full nội thất"}]}`
	const original = "𝗳𝘂𝗹𝗹 𝗻𝗼̣̂𝗶 𝘁𝗵𝗮̂́𝘁"
	got, err := knowledge.ParseProfileOutput(cfg, reply, "abc "+original+" xyz")
	if err != nil || len(got) != 1 || got[0].Excerpt != original {
		t.Fatalf("styled quote: %+v %v", got, err)
	}
	for _, source := range []string{"full nội thật", "full nội", "𝗳𝘂𝗹𝗹 nội thấtX"} {
		if _, err := knowledge.ParseProfileOutput(cfg, reply, source); err == nil {
			t.Errorf("accepted %q", source)
		}
	}
	if _, err := knowledge.ParseProfileOutput(cfg, strings.Replace(reply, "full nội thất", "size 52", 1), "size 5²"); err == nil {
		t.Fatal("mismatched numeric glyphs")
	}
}
