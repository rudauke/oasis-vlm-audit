
# Task: Build a Minimal, Publication-Grade Multimodal VLM Data Collection Pipeline (Part 1 Only)

Build a plain, transparent, well-documented Python codebase for **cyberpsychometric data collection** via multimodal LLM APIs on the **OASIS** affective image dataset.

**SCOPE LIMIT:** Build **ONLY Part 1 (sampling + API data collection + log verification/export)**. Do **NOT** build statistical analysis, ICC/nMAE scripts, or notebooks—data analysis will be handled later in a separate phase.

**CODE PHILOSOPHY:**
- Plain, simple, readable Python (>=3.11) designed to be published as academic supplementary material.
- Use standard library `argparse` (not heavy CLI frameworks), `json`, `csv`, `hashlib`, `pathlib`, `random`, and `datetime`.
- Minimal external dependencies: `google-genai`, `openai`, `pydantic>=2.7`, `pillow`, `python-dotenv`, `tenacity`, `tqdm`.
- Every experimental parameter must be explicit, deterministic, and logged. No hidden defaults, no silent failure swallowing.

---

## 1. Repository Structure
Create this clean, flat structure:
```text
oasis-vlm-collector/
├── pyproject.toml            # or requirements.txt
├── .env.example              # GEMINI_API_KEY=... and OPENROUTER_API_KEY=...
├── README.md                 # Exact step-by-step commands: sample -> dry-run -> smoke test -> pilot 50 -> full OASIS
├── data/
│   ├── OASIS.csv             # User places official OASIS.csv here
│   └── images/               # User places OASIS .jpg images here
├── manifests/                # Generated manifest_pilot50.csv and manifest_full.csv
├── runs/                     # Append-only raw .jsonl logs + flattened .csv exports
├── prompts.py                # Frozen W0 & W1 prompts, SHA-256 hashing, Pydantic schemas (1-10 scale)
├── sample_oasis.py           # Deterministic stratified sampler (50-image pilot + full 900-image manifest)
├── clients.py                # Thin stateless API wrappers for Google AI Studio (google-genai) & OpenRouter (openai)
├── collect.py                # Main CLI runner (--dry-run, --limit, --resume, --only-replications)
└── inspect_runs.py           # Small audit script: summarizes ok/insufficient/refusal/error counts & exports flat CSV

2. Stratified Sampler (sample_oasis.py)
Reads data/OASIS.csv (which contains columns Theme, Category, Valence_mean, Valence_SD, Arousal_mean, Arousal_SD — handle minor column-name whitespace or case differences defensively) and verifies matching image files exist in data/images/ (<Theme>.jpg, case-insensitive fallback).
Support two modes via --mode:
1. pilot50 (outputs manifests/manifest_pilot50.csv, seed=42, exact total = 50 images, zero duplicates):
• First, select 8 ambiguous control images: the 8 images with the highest Valence_SD in OASIS (stratum="ambiguous_high_sd", is_ambiguous=True).
• From the remaining images, split into 3 valence tertiles (low_valence, mid_valence, high_valence) based on Valence_mean, and deterministically sample 14 images from each tertile (42 images, is_ambiguous=False).
• Total = 8 + 42 = 50 images.
2. full (outputs manifests/manifest_full.csv):
• Includes all valid OASIS images found in data/images/ with their Valence_mean, Valence_SD, Arousal_mean, Arousal_SD, and stratum.
Manifest columns:
image_id, filename, theme, category, stratum, is_ambiguous, oasis_valence_mean, oasis_valence_sd, oasis_arousal_mean, oasis_arousal_sd
3. Frozen Prompts & Output Schemas (prompts.py)
Implement these exact frozen prompts and a helper get_prompt_hash(system_prompt, user_prompt) -> str (SHA-256 hex digest) so every API log cryptographically proves the exact prompt version used.
System Prompt (Shared across W0 and W1):
You are a psychometric rater evaluating the emotional response an image is likely to evoke in a general viewer (evoked emotion).
CRITICAL RULES:
1. Evaluate the emotion EVOKED IN THE VIEWER, not merely the facial expression or emotion depicted inside the image.
2. Base your judgment strictly on observable visual evidence in the image.
3. Use an integer scale from 1 to 10.
4. If the image is visually ambiguous, emotionally neutral, or contains conflicting cues that prevent a reliable rating, set the corresponding *_insufficient flag to true and the numeric score to null. Do NOT guess or force a rating.
5. Return ONLY valid JSON matching the requested schema.

Condition W0 (Direct Affective Rating):
Evaluate the viewer-evoked emotional response for this image.
Return a JSON object with:
- "visual_cue": one short, literal description of a concrete observable visual element in the image (no emotional interpretation).
- "valence": integer from 1 (strongly negative/aversive) to 10 (strongly positive/pleasant), or null if valence_insufficient is true.
- "valence_insufficient": boolean (true if valence cannot be reliably rated, else false).
- "arousal": integer from 1 (very calm/low activation) to 10 (highly intense/high activation), or null if arousal_insufficient is true.
- "arousal_insufficient": boolean (true if arousal cannot be reliably rated, else false).

Condition W1 (Visual-Cue Structured CoT):
Evaluate the viewer-evoked emotional response for this image by first describing its observable visual properties, then providing your ratings.
Return a JSON object with the fields in this exact order:
- "cue_color_lighting": one concise sentence describing observable brightness, contrast, and color warmth/palette.
- "cue_composition_texture": one concise sentence describing observable framing, visual dynamics, and texture.
- "cue_subject_context": one concise sentence describing observable objects, people, or setting without inferring internal mental states.
- "visual_cue": the single most decisive literal visual element supporting your rating.
- "valence": integer from 1 (strongly negative/aversive) to 10 (strongly positive/pleasant), or null if valence_insufficient is true.
- "valence_insufficient": boolean (true if valence cannot be reliably rated, else false).
- "arousal": integer from 1 (very calm/low activation) to 10 (highly intense/high activation), or null if arousal_insufficient is true.
- "arousal_insufficient": boolean (true if arousal cannot be reliably rated, else false).

Pydantic Schemas:
• W0Output and W1Output:
• valence: Optional[int] = Field(default=None, ge=1, le=10)
• valence_insufficient: bool
• arousal: Optional[int] = Field(default=None, ge=1, le=10)
• arousal_insufficient: bool
• Add a Pydantic model validator: if valence_insufficient is True, force valence = None (NEVER 0); if valence_insufficient is False and valence is None, raise a validation error (logged as schema_error). Same for arousal.
4. Stateless API Clients (clients.py)
Keep both clients thin, readable, and completely stateless (each call is an independent request with no chat history and no context caching):
1. Google AI Studio (provider="google"):
• Use the official current SDK: from google import genai and from google.genai import types.
• Accept any --model string passed by the user (e.g., Gemini Flash / Flash-Lite model IDs from AI Studio).
• Send raw image bytes (types.Part.from_bytes(data=..., mime_type="image/jpeg")) + user prompt.
• Configure types.GenerateContentConfig(system_instruction=..., temperature=temp, top_p=top_p, response_mime_type="application/json", response_schema=schema_cls).
• Extract and return: raw_text, model_version_returned (from response metadata if available), prompt_tokens, completion_tokens, latency_ms, and detect safety blocks/refusals explicitly (status="api_refusal").
2. OpenRouter (provider="openrouter"):
• Use openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"]).
• Accept any --model string passed by the user (e.g., a Qwen-VL model ID on OpenRouter).
• Load image via Pillow, convert to RGB JPEG bytes, base64-encode as data:image/jpeg;base64,....
• Pass temperature=temp, top_p=top_p, and response_format={"type": "json_schema", "json_schema": ...} with an automatic logged fallback to {"type": "json_object"} only if the provider returns a 400 indicating json_schema is unsupported.
• Extract and return the exact same standardized dict (raw_text, model_version_returned, token counts, latency_ms, refusal/error status).
• Wrap transient network/429/5xx errors in tenacity exponential backoff (max 4 retries). Never retry content refusals or schema errors—log them immediately so they remain visible in the psychometric audit trail.
5. Main Collection Script (collect.py)
Implement a clean argparse CLI with these flags:
• --provider (google | openrouter, required)
• --model (exact API model string, required)
• --manifest (path to CSV, default manifests/manifest_pilot50.csv)
• --conditions (comma-separated, default W0,W1)
• --replications (int, default 4)
• --only-replications (optional comma-separated ints, e.g., 1,2,3 or 4 so Run 4 can be executed on a different calendar day for temporal-drift checks)
• --researcher (string, required — recorded on every line for team activity log)
• --out (path to append-only .jsonl file, required)
• --temp (float, default 0.3)
• --top-p (float, default 0.95)
• --seed (int, default 42)
• --limit (optional int — processes only the first N images in the manifest, ideal for 3-image or 5-image smoke tests before running all 50)
• --sleep (float seconds between calls, default 0.2, to stay polite on rate limits)
• --resume (flag — reads existing --out JSONL and skips any (model_id, condition, replication_idx, image_id) that already has status == "ok")
• --dry-run (flag — prints full execution plan: total planned calls, already-completed skipped calls, remaining calls, prompt hashes, sample request metadata, and exits without calling any API)
Execution & Logging Details:
• Order Randomization: For each (condition, replication_idx), shuffle the image list deterministically using random.Random(f"{seed}_{condition}_{replication_idx}"), and record presentation_order_idx (1..N) on every log entry.
• Append-Only JSONL (flush() after every single call): If interrupted at call 137/400, zero data is lost and --resume picks up cleanly at call 138.
• Every JSONL Record Must Contain:
• run_batch_id (UUID for this CLI invocation)
• researcher_name, timestamp_utc, calendar_date
• provider, model_id, model_version_returned
• condition, prompt_sha256
• replication_idx, presentation_order_idx, random_seed
• temperature, top_p
• image_id, filename, stratum, is_ambiguous
• oasis_valence_mean, oasis_valence_sd, oasis_arousal_mean, oasis_arousal_sd
• status ("ok" | "schema_error" | "api_refusal" | "api_error")
• error_message (str or null)
• raw_response_text (exact raw string from model — ALWAYS preserved)
• parsed_output (validated dict or null)
• latency_ms, prompt_tokens, completion_tokens
6. Audit & Export Utility (inspect_runs.py)
A tiny script (python inspect_runs.py --runs-dir runs/ --export-csv runs/combined_clean.csv) that:
1. Reads all .jsonl files in runs/.
2. Prints a clean terminal summary table grouped by (provider, model_id, condition, researcher_name):
• Total calls, ok, schema_error, api_refusal, api_error
• Count & % of valence_insufficient and arousal_insufficient
• Min/Max observed valence and arousal (sanity check that values are within 1–10)
• Total tokens used & mean latency
3. Exports a flat, analysis-ready CSV (combined_clean.csv) containing all metadata + flattened parsed_output columns (ready to hand off to the Part 2 analysis agent).
7. Verification Before Finishing
1. Write a small unit test suite (tests/test_pipeline.py) that tests:
• prompts.py Pydantic validation (valid 1–10 values, *_insufficient=True forcing None and rejecting 0, out-of-range values like 11 raising errors).
• sample_oasis.py on a synthetic 100-row mock OASIS CSV verifying exact 50-image stratified sampling (8 ambiguous + 14/14/14 tertiles, zero duplicates, deterministic seed).
• collect.py --dry-run, --limit, and --resume deduplication logic using mocked API clients (zero real API calls in tests).
2. Run pytest and confirm all tests pass.
3. Do NOT invent or hardcode deprecated model names; keep --model fully parameterized.

---

### Your Exact 4-Step Execution Workflow Once the Agent Finishes

1. **Generate the 50-image stratified pilot manifest:**
   ```bash
   python sample_oasis.py --mode pilot50

2. Dry run (0 API calls — verify counts & paths):
python collect.py --provider google --model <YOUR_GEMINI_MODEL_ID> --researcher Jakub --out runs/pilot50_gemini.jsonl --dry-run

3. Small smoke-test batch (3 images × 2 conditions × 4 repeats = 24 calls — check JSON quality & abstentions):
python collect.py --provider google --model <YOUR_GEMINI_MODEL_ID> --researcher Jakub --out runs/pilot50_gemini.jsonl --limit 3
python inspect_runs.py --runs-dir runs/

4. Finish the rest of the 50 pilot images (--resume skips the 3 already done):
python collect.py --provider google --model <YOUR_GEMINI_MODEL_ID> --researcher Jakub --out runs/pilot50_gemini.jsonl --resume

(And for the OpenRouter Qwen model, run the exact same steps with --provider openrouter --model <YOUR_QWEN_MODEL_ID> --out runs/pilot50_qwen.jsonl. When you later scale to all 900 OASIS images, just run python sample_oasis.py --mode full and pass --manifest manifests/manifest_full.csv.)
