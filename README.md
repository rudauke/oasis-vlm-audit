# OASIS VLM Cyberpsychometric Data Collection (Part 1)

Minimal, publication-grade pipeline for collecting viewer-evoked valence and arousal ratings on the **OASIS** affective image dataset across stateless multimodal LLM APIs (Google AI Studio & OpenRouter).

## Setup

1. Install dependencies with `uv`:
   ```bash
   uv sync
   ```
2. Configure API keys:
   ```bash
   cp .env.example .env
   # Add GEMINI_API_KEY and/or OPENROUTER_API_KEY in .env
   ```
3. Place `OASIS.csv` at `data/OASIS.csv` and the `.jpg` images at `data/images/` (or pass `--oasis-csv` and `--images-dir` overrides).

---

## Step-by-Step Workflow

### 1. Generate the 50-image stratified pilot manifest
```bash
uv run python sample_oasis.py --mode pilot50
```
*(Or with custom paths, e.g. `--oasis-csv OASIS_database_2016/OASIS.csv --images-dir OASIS_database_2016/images`.)*

To optionally exclude NSFW/gore themes before sampling (unfiltered by default; writes `manifests/excluded_<mode>.csv` when active):
```bash
uv run python sample_oasis.py --mode pilot50 --exclude-file config/exclude_nsfw.txt
# or ad-hoc prefixes:
uv run python sample_oasis.py --mode pilot50 --exclude-prefixes "nude,bdsm"
```

### 2. Dry run (0 API calls — verify counts, order, and prompt SHA-256 hashes)
```bash
uv run python collect.py \
  --provider google \
  --model <YOUR_GEMINI_MODEL_ID> \
  --researcher <YOUR_NAME> \
  --out runs/pilot50_google.jsonl \
  --dry-run
```

### 3. Small smoke-test batch (3 images × 2 conditions × 4 replications = 24 calls)
```bash
uv run python collect.py \
  --provider google \
  --model <YOUR_GEMINI_MODEL_ID> \
  --researcher <YOUR_NAME> \
  --out runs/pilot50_google.jsonl \
  --limit 3

uv run python inspect_runs.py --runs-dir runs/
```

### 4. Complete the remaining 50 pilot images (`--resume` skips completed `ok` calls)
```bash
uv run python collect.py \
  --provider google \
  --model <YOUR_GEMINI_MODEL_ID> \
  --researcher <YOUR_NAME> \
  --out runs/pilot50_google.jsonl \
  --resume
```

For OpenRouter, run the same steps with `--provider openrouter --model <YOUR_OPENROUTER_MODEL_ID> --out runs/pilot50_openrouter.jsonl`. You can pin a single upstream provider with `--openrouter-provider <PROVIDER_SLUG>` (sets `allow_fallbacks: false` and `require_parameters: true`) and control hidden reasoning with `--openrouter-reasoning-effort none` (choices: `none|minimal|low|medium|high|xhigh`).

For Google `gemini-3.5*` / `gemini-4*` models (or whenever `--temp none --top-p none` is passed), `collect.py` automatically omits `temperature` and `top_p` and logs `sampling_mode: "server_default"`.

`--resume` checks `prompt_sha256` consistency (exiting with an error if the prompt version changed), `thinking_tokens` are logged when returned by providers, and `inspect_runs.py` audits JSON key order (`order_ok` in CSV, `ord_err` in summary table).

To run temporal-drift replications on separate calendar days, use `--only-replications 1,2,3` on Day 1 and `--only-replications 4` on Day 2.

### 5. Audit and export flat CSV (all statuses preserved)
```bash
uv run python inspect_runs.py --runs-dir runs/ --export-csv runs/combined_clean.csv
```

### 6. Scale to the full OASIS dataset
```bash
uv run python sample_oasis.py --mode full
uv run python collect.py \
  --provider google \
  --model <YOUR_GEMINI_MODEL_ID> \
  --manifest manifests/manifest_full.csv \
  --researcher <YOUR_NAME> \
  --out runs/full_google.jsonl
```

---

## Running Tests
```bash
uv run pytest -v
# Or with Part 2 analysis tests:
uv run --group analysis pytest -v
```

---

## Part 2: Cyberpsychometric Analysis & Interactive Report (Marimo)

Install the isolated analysis dependencies and launch the reactive Marimo report:
```bash
uv sync --group analysis
uv run --group analysis marimo edit analysis/report.py
# Or read-only app mode:
uv run --group analysis marimo run analysis/report.py
```
