# OASIS VLM Cyberpsychometric Audit

A two-part, reproducible pipeline for auditing viewer-evoked affective ratings (**valence** and **arousal**) produced by stateless Vision-Language Models (VLMs) on the **OASIS** affective image dataset across Google AI Studio and OpenRouter:

- **Part 1 — Stateless Data Collection & Audit**: Stratified OASIS sampling, frozen SHA-256-hashed prompts (`W0` direct rating vs. `W1` visual-cue chain-of-thought), strict Pydantic v2 structured output validation, and append-only JSONL logging.
- **Part 2 — Cyberpsychometric Analysis (`marimo`)**: Reactive statistical notebook and reusable metrics library computing test-retest reliability, human-norm validity, cross-model calibration, W0 vs. W1 paired effects, operational decision stability, and multi-day temporal drift.

---

## Key Methodological Features

- **Frozen, SHA-256-Hashed Prompts (`W0` / `W1`)**: `SYSTEM_PROMPT`, `W0_USER_PROMPT`, and `W1_USER_PROMPT` in `prompts.py` use an explicit `5–6` neutral midpoint anchor and are hashed into every log record (`prompt_sha256`).
- **Explicit Abstention Before Scoring**: Models must set `valence_insufficient` / `arousal_insufficient` before outputting numeric `1–10` ratings; `*_insufficient: true` coerces scores to `null` rather than forcing guesses on ambiguous stimuli.
- **Reproducible Pre-Stratification Theme Exclusion**: `sample_oasis.py` is unfiltered by default and supports `--exclude-file config/exclude_nsfw.txt` or `--exclude-prefixes` applied *before* selecting the top-8 `ambiguous_high_sd` controls and valence tertiles, writing a companion `manifests/excluded_<mode>.csv` audit log.
- **Honest Sampling Provenance**: For Google `gemini-3.5*` / `gemini-4*` models (or when `--temp none --top-p none` is passed), `collect.py` omits `temperature` and `top_p` and logs `sampling_mode: "server_default"` with `temperature: null, top_p: null` rather than misreporting custom parameters.
- **OpenRouter Provider Pinning & Parity**: `clients.py` passes raw `.jpg`/`.jpeg` bytes without re-compression (RGB/grayscale JPEG pass-through), sends `require_parameters: true`, supports single-provider pinning (`--openrouter-provider` with `allow_fallbacks: false`), logs `openrouter_provider_requested` / `openrouter_provider_returned`, and supports explicit reasoning control (`--openrouter-reasoning-effort`).
- **Append-Only Resumable Logs & Key-Order Audit**: Every call flushes immediately to `.jsonl`. `--resume` deduplicates on `(model_id, condition, prompt_sha256, replication_idx, image_id)` and aborts if `prompt_sha256` differs. `inspect_runs.py` audits JSON key order (`order_ok` in CSV, `ord_err` in summary) and logs `thinking_tokens`.

---

## Repository Structure

```text
oasis-vlm-audit/
├── prompts.py                  # Frozen W0/W1 prompts, SHA-256 hashing, Pydantic v2 schemas
├── sample_oasis.py             # Deterministic stratified sampler (pilot50 / full)
├── clients.py                  # Stateless Google AI Studio & OpenRouter API clients
├── collect.py                  # Append-only CLI collection runner with --resume & --dry-run
├── inspect_runs.py             # Terminal audit summary & flat CSV exporter
├── config/
│   └── exclude_nsfw.txt        # Optional starter NSFW / graphic violence theme prefixes
├── analysis/
│   ├── __init__.py
│   ├── metrics.py              # Psychometric metrics, ICCs, validity, DFR, drift
│   └── report.py               # Interactive Marimo notebook
├── tests/
│   ├── test_pipeline.py        # Offline Part 1 unit tests
│   └── test_metrics.py         # Offline Part 2 psychometric unit tests
├── .env.example                # API key template
├── pyproject.toml              # Project metadata & uv dependency groups
└── README.md
```

Runtime directories (`data/`, `manifests/`, `runs/`, `reports/`) are gitignored and created locally as needed.

---

## Setup (macOS / Linux with `uv`)

### 1. Prerequisites & Installation

Requires **Python >= 3.11** and [`uv`](https://docs.astral.sh/uv/).

```bash
# Part 1 (data collection & audit)
uv sync

# Part 1 + Part 2 (adds marimo, pandas, numpy, scipy, matplotlib, seaborn)
uv sync --group analysis
```

### 2. API Keys (`.env`)

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY and/or OPENROUTER_API_KEY
```

### 3. OASIS Dataset Setup

> **Note**: OASIS images and normative ratings are **not** distributed in this repository.

Obtain the **Open Affective Standardized Image Set (OASIS)** from the dataset authors (Kurdi, Lozano, & Banaji, 2017) and place:
- `OASIS.csv` at `data/OASIS.csv`
- Image `.jpg` files at `data/images/`

Alternatively, keep the dataset elsewhere and pass `--oasis-csv <PATH>` and `--images-dir <PATH>` to `sample_oasis.py` and `--images-dir <PATH>` to `collect.py`.

---

## Part 1 — Data Collection Workflow

### 1. Generate Stratified Manifests

```bash
# 50-image stratified pilot (8 high-SD ambiguous + 14 low / 14 mid / 14 high valence tertiles)
uv run python sample_oasis.py --mode pilot50

# Optional: exclude NSFW/gore themes prior to stratification (writes manifests/excluded_pilot50.csv)
uv run python sample_oasis.py --mode pilot50 --exclude-file config/exclude_nsfw.txt
# Or ad-hoc prefixes:
uv run python sample_oasis.py --mode pilot50 --exclude-prefixes "nude,bdsm"

# Full OASIS dataset
uv run python sample_oasis.py --mode full --exclude-file config/exclude_nsfw.txt
```

### 2. Dry Run (0 API Calls)

Verify manifest counts, presentation order, sampling mode, and prompt SHA-256 hashes before spending API quota:

```bash
uv run python collect.py \
  --provider google \
  --model <MODEL_ID> \
  --researcher <RESEARCHER> \
  --out runs/pilot50_google.jsonl \
  --dry-run
```

### 3. Smoke Test (3 Images) & Audit

Run 3 images across `W0,W1` × 4 replications (24 calls) and inspect the summary table:

```bash
uv run python collect.py \
  --provider google \
  --model <MODEL_ID> \
  --researcher <RESEARCHER> \
  --out runs/pilot50_google.jsonl \
  --limit 3

uv run python inspect_runs.py --runs-dir runs/
```

### 4. Pilot / Multi-Day Temporal Split (`--only-replications` + `--resume`)

Run replications 1–3 on Day 1 and replication 4 on Day 2 using `--resume` to skip already-completed `ok` calls:

**Google AI Studio:**
```bash
# Day 1 (replications 1–3)
uv run python collect.py \
  --provider google \
  --model <MODEL_ID> \
  --researcher <RESEARCHER> \
  --only-replications 1,2,3 \
  --out runs/pilot50_google.jsonl \
  --resume

# Day 2 (replication 4)
uv run python collect.py \
  --provider google \
  --model <MODEL_ID> \
  --researcher <RESEARCHER> \
  --only-replications 4 \
  --out runs/pilot50_google.jsonl \
  --resume
```

**OpenRouter (with provider pinning & reasoning control):**
```bash
# Day 1 (replications 1–3)
uv run python collect.py \
  --provider openrouter \
  --model <OPENROUTER_MODEL_ID> \
  --openrouter-provider <PROVIDER_SLUG> \
  --openrouter-reasoning-effort none \
  --researcher <RESEARCHER> \
  --only-replications 1,2,3 \
  --out runs/pilot50_openrouter.jsonl \
  --resume

# Day 2 (replication 4)
uv run python collect.py \
  --provider openrouter \
  --model <OPENROUTER_MODEL_ID> \
  --openrouter-provider <PROVIDER_SLUG> \
  --openrouter-reasoning-effort none \
  --researcher <RESEARCHER> \
  --only-replications 4 \
  --out runs/pilot50_openrouter.jsonl \
  --resume
```

For full-dataset collection, pass `--manifest manifests/manifest_full.csv` and a new `--out` path (e.g., `runs/full_google.jsonl`).

### 5. Export Audit CSV

Exports **all** JSONL rows (including `schema_error`, `api_refusal`, and `api_error`) with `order_ok`, `thinking_tokens`, `sampling_mode`, and provider provenance:

```bash
uv run python inspect_runs.py --runs-dir runs/ --export-csv runs/combined_clean.csv
```

---

## Part 2 — Psychometric Analysis (`marimo`)

Launch the interactive Marimo report or export a static HTML report:

```bash
# Interactive notebook editor
uv run --group analysis marimo edit analysis/report.py

# Read-only app mode
uv run --group analysis marimo run analysis/report.py

# Export static HTML report
uv run --group analysis marimo export html analysis/report.py -o reports/report.html
```

### Computed Metrics (`analysis/metrics.py`)

- **Run Coverage & Integrity**: Call counts by status, `ord_err`, `thinking_tokens`, and abstention rates overall and by stratum.
- **Test-Retest Reliability**: `ICC(2,1)`, `ICC(2,k)`, `ICC(3,1)`, and `ICC(3,k)` with exact McGraw & Wong (1996) 95% confidence intervals, Koo & Li (2016) interpretation classes, within-item SD, and Spearman-Brown projected runs to reach 0.90.
- **Human-Norm Validity (vs. OASIS)**: Pearson `r`, Spearman `rho`, Lin's `CCC`, normalized `nMAE`, `RMSE`, and signed bias on `[0, 1]`-normalized scales with deterministic 95% bootstrap CIs (overall and stratified).
- **Cross-Model Agreement**: Pairwise `nMAE` (`<=0.05` Near-ideal, `<=0.10` Moderate, `<=0.20` Low, `>0.20` Non-acceptable), calibration bias, and cross-model `ICC(2,1)` vs. `ICC(3,1)`.
- **W0 vs. W1 Paired Comparison**: Per-image paired accuracy (`nMAE`) and stability (`SD`) deltas with Wilcoxon signed-rank p-values and 95% bootstrap CIs.
- **Operational Decision Stability**: Configurable `SHOW` / `BLUR` / `DEFER_TO_USER` content-filter rules, Within-Model Decision Flip Rate (DFR), and Cross-Model Decision Disagreement.
- **Temporal Drift**: Automatically compares earliest vs. later `calendar_date` replications when `>= 2` dates are present.

---

## Testing & Validation

All unit tests run completely offline using mocked API responses and synthetic data:

```bash
uv run --group analysis pytest -v
uv run --group analysis marimo check analysis/report.py
```

---

## References & Attribution

- Kurdi, B., Lozano, S., & Banaji, M. R. (2017). Introducing the Open Affective Standardized Image Set (OASIS). *Behavior Research Methods*, 49(2), 457–470. https://doi.org/10.3758/s13428-016-0715-3
- Koo, T. K., & Li, M. Y. (2016). A guideline of selecting and reporting intraclass correlation coefficients for reliability research. *Journal of Chiropractic Medicine*, 15(2), 155–163. https://doi.org/10.1016/j.jcm.2016.02.012
