# Local VLM Research & Extraction Optimization Notes

Date: 2026-12-22
Target hardware: `mytecor-homelab` ([lattice](https://github.com/mytecor/lattice), Intel N100 4c AVX2/AVX_VNNI, Intel UHD Graphics ADL-N 24 EU, 15 GiB RAM with ~5.0–5.5 GiB available, 0 swap, NixOS).
Runtime: `llama-cpp` / `llama-cpp-vulkan` 0.8.0 (build 11960), `--reasoning off`, `-c 4096 -t 4 -np 1`.

## Benchmark Setup

Evaluated 4 VLM families (6 Q4 GGUF + `mmproj` models) directly on `mytecor-homelab` against 6 real `rentals.image` JPEGs fetched from `depot` (3 `interior`: 352×640, 720×1280, 768×1024; 1 `common`: 352×640; 1 `exterior`: 960×1280; 1 `other`: 956×717) using the production `rentals.image` prompt and `CanonicalFactsJSONSchema`, compared against existing production `smart` (`deepseek/deepseek-v4.1-flash-1017` / `gemini-3.8-flash`) extractions.

### Results Summary (Vulkan iGPU `-ngl 99`)

| Model (GGUF Q4 + `mmproj`) | Disk size | Prefill (960×1280 → 512px / budget) | Decode | JSON / `frame_type` | Verdict for `rentals.image` |
|---|---:|---:|---:|---|---|
| **LFM2.5-VL-450M** (`Q4_K_M` + `Q8_0`) | 0.32 GB | 18.6s (CPU: 50.5s) / 2.4s @ 352×640 | 25.7 t/s (CPU: 28–39) | 6/6 JSON, 1/6 `ft` | Unusable — parrots prompt words (`appliances`, `furnishings`, `interior\|common\|exterior`) |
| **LFM2.5-VL-1.6B** (`Q4_K_M` + `Q8_0`) | 1.25 GB | 96.0s (2073 tok) | 10.6 t/s | 5/6 JSON, 0/6 `ft` | Unusable — heavy tiling, loops on `interior2`, parrots enum string |
| **MiniCPM-V 4.6 (1.3B)** (`Q4_K_M` + `Q8_0`) | 1.20 GB | 37.8s → **5.3s** (512px, **7.1×**) | 10.8 t/s | 1 stub fact (GBNF) / broken JSON (no GBNF) | Unusable for multi-rule JSON — strong vision compression (94–486 tok), but 0.8B decoder cannot follow schema |
| **Qwen3.5-0.8B** (`Q4_K_M` + `F16`) | 0.70 GB | 29.1s → **4.1s** (512px, **7.1×**) | 11.0 t/s | Loops / `[]` | Unusable — sees basic objects, breaks keys and loops |
| **Qwen3.5-2B** (`Q4_K_M` + `F16`) | 1.86 GB | 37.1s → **10.6s** (512px, **3.5×**) | 5.2 t/s Vulkan (**8–10 t/s CPU**) | `{"facts":[]}` bug (GBNF); syntax errors (no GBNF) | Borderline — sees scenes accurately, but breaks JSON/keys without prompt redesign |
| **Gemma 4 E2B** (`Q4_0` + `Q8_0`) | 3.24 GB | **19.0s** (`tok280`, warm) / **9.4s** (`tok70`, cold) | 4.4–4.5 t/s | **6/6** JSON, **5/6** `ft`, 0 loops | **Only viable local model** — 0 hallucinations, 0 PII leaks, clean schema adherence |

## Key Findings

1. **Sub-2B models collapse on complex structured extraction**: `rentals.image` combines frame classification, up to 12 scoped facts, canonical English formatting, and PII/watermark prohibitions. Models ≤ 1.6B echo prompt text or break JSON.
2. **`Gemma 4 E2B` quality vs cloud `smart` (`deepseek-v4.1-flash-1017`)**:
   - Captures ~80–85% of major visible features (kitchen, cabinets, sink, dining set, shower, glass railing, AC, balcony, flooring, lighting) with zero hallucinations and zero PII/watermark leakage.
   - Loses fine qualifiers (`<subject> | <q1>; <q2>` tends to flatten, misses small items like `breeze block screen`, `toilet`, `wall fan`, `ceiling-mounted`), occasionally adds non-rental noise (`bright blue sky`), and over-assigns `fact:unit` / `interior` on ambiguous `common` / `other` frames.
3. **Decode token count is the main latency bottleneck on N100, not image encoding**:
   - Intel N100 single-channel RAM bandwidth caps `Gemma 4 E2B` decode at ~4.4–4.5 t/s (physical ceiling ~5–9 t/s across any runtime).
   - With verbose pretty-printed `value_json` + `value_text`, `Gemma 4 E2B` emits 500–980 tokens per image (~120–210s/img ≈ 20 img/h, ~98 days for a 47k backlog).
   - Dropping redundant `value_json` + compact JSON cuts output to ~150–220 tokens (~40–55s/img ≈ 70–90 img/h), viable for steady-state new listings (~1,800–2,000 img/day) while keeping cloud `smart` (or a Mac tunnel worker) for large backfills.
4. **Intel N100 iGPU via `llama-cpp-vulkan` helps prefill significantly**:
   - Vision encoding and prompt prefill are 1.7–2.7× faster on Vulkan iGPU than CPU, and keep CPU cores free for `cpu-max` and `gliner-server`.
   - `llama-server` KV-cache prefix reuse drops `Gemma 4 E2B` warm prompt eval to 5.8–19.0s.
5. **Image resizing (`512–640px` long side) is a universal 3.5–7.1× prefill win**:
   - Downscaling 960×1280 JPEGs to 512px (JPEG q=85) cuts base64 payload 4–5× (136 KB → 25 KB) and prefill 3.5–7.1× without losing room/furniture/appliance recognition.
   - Resizing belongs in `knowledge` (`fetchImageRequestAsDataURI`, controlled per profile via `image_max_dim`), **not** in `depot` (originals stay lossless and content-addressed by `sha256`). For local `llama-server`, `--image-max-tokens` serves as a secondary safety cap.
6. **Other Gemma variants**:
   - `Gemma 4 E4B` (4.91 GB in `Q4_0` + `mmproj Q8_0`) does not fit safely in N100's ~5 GiB free RAM (0 swap); only viable on Mac over SSH tunnel.
   - `Gemma 4 E2B QAT` (`google/gemma-4-E2B-it-qat-q4_0-gguf`, 3.19 GB + mmproj) may improve detail quality at +480 MB RAM cost.
   - `Gemma 3 4B` (3.18 GB) has 4B active parameters per token (slower decode) and lacks dynamic visual token budgets.

## Decision & Future Roadmap

**Current decision**: Keep production `rentals.image` on cloud `smart` for now.

### Universal Optimizations (Implemented)
- **Per-profile `image_max_dim`** in `knowledge` (`ProfileConfig.ImageMaxDim`, applied in `llmclient` when `inline_image: true`, preserving aspect ratio and encoding resized non-alpha images as JPEG q=85).
- **Drop redundant `value_json` from `rentals.image` prompt** and parse `"<subject> | <qualifier1>; <qualifier2>"` deterministically in `apartments` (`FactViewToObservation`), cutting VLM output tokens by ~50–60% on both current cloud `smart` and future local VLMs.

### Future Steps (If/When Deploying Local VLM on `lattice`)
1. **Benchmark `llama-server` speedups for `Gemma 4 E2B`**:
   - Test `mtp-gemma-4-E2B-it-Q4_0.gguf` (56.5 MB speculative decoding head) on compact JSON output.
   - Test hybrid CPU AVX_VNNI decode + Vulkan vision encoder (`-ngl 0 --mmproj-offload`) and quantized KV cache (`-ctk q8_0 -ctv q8_0`).
   - Compare `--image-max-tokens 140` vs `70` and `Gemma 4 E2B QAT` on a 30-image validation slice.
2. **Add 1–2 short few-shot examples** to the local `rentals.image` system prompt (amortized by KV-cache prefix reuse) to enforce `<subject> | <qualifier>` formatting and fix `scope` / `frame_type` edge cases.
3. **Homelab NixOS packaging (`lattice`)**:
   - Enable `zramSwap` (4–6 GiB) on `mytecor-homelab` before running a 3+ GB VLM alongside `cpu-max` and `gliner-server`.
   - Run `llama-server` with `--sleep-idle-seconds 600`, `--parallel 1`, and `LLM_SYNC_CONCURRENCY = 1` on the local VLM route.
4. **Hybrid routing in `llm-gateway`**:
   - Optionally add a Mac tunnel VLM worker (mirroring `mac-llama-embedding`) capable of running `Gemma 4 E4B` / `Qwen3.5-4B+` for fast backfills, with N100 `Gemma 4 E2B` as low-power steady-state fallback.
