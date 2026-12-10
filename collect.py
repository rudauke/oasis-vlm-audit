"""Main CLI runner for OASIS multimodal VLM data collection."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from pydantic import ValidationError
from tqdm import tqdm

from clients import PROVIDER_CLIENTS
from prompts import CONDITION_PROMPTS, CONDITION_SCHEMAS, SYSTEM_PROMPT, get_prompt_hash


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _parse_conditions(raw: str) -> list[str]:
    conditions = [item.strip() for item in raw.split(",") if item.strip()]
    if not conditions:
        raise ValueError("At least one condition must be specified.")
    for cond in conditions:
        if cond not in CONDITION_PROMPTS:
            raise ValueError(
                f"Unknown condition '{cond}'. Expected one of {sorted(CONDITION_PROMPTS)}"
            )
    return conditions


def _parse_replications(replications: int, only_replications: str | None) -> list[int]:
    if only_replications:
        reps = [int(item.strip()) for item in only_replications.split(",") if item.strip()]
        if not reps or any(r < 1 for r in reps):
            raise ValueError("--only-replications must be positive integers.")
        return reps
    if replications < 1:
        raise ValueError("--replications must be >= 1.")
    return list(range(1, replications + 1))


def load_manifest(manifest_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load manifest CSV rows, optionally slicing to the first `limit` images."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "image_id": row["image_id"],
                    "filename": row["filename"],
                    "theme": row["theme"],
                    "category": row["category"],
                    "stratum": row["stratum"],
                    "is_ambiguous": _parse_bool(row["is_ambiguous"]),
                    "oasis_valence_mean": float(row["oasis_valence_mean"]),
                    "oasis_valence_sd": float(row["oasis_valence_sd"]),
                    "oasis_arousal_mean": float(row["oasis_arousal_mean"]),
                    "oasis_arousal_sd": float(row["oasis_arousal_sd"]),
                }
            )
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be >= 1.")
        rows = rows[:limit]
    return rows


class PromptHashMismatchError(ValueError):
    """Raised when --resume encounters an existing ok record with a different prompt_sha256."""


def load_completed_keys(
    out_path: Path,
    *,
    model_id: str | None = None,
    expected_prompt_hashes: dict[str, str] | None = None,
) -> set[tuple[str, str, str, int, str]]:
    """Collect (model_id, condition, prompt_sha256, replication_idx, image_id) with status == 'ok'."""
    completed: set[tuple[str, str, str, int, str]] = set()
    if not out_path.is_file():
        return completed

    with out_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL line {line_num} in {out_path}: {exc}") from exc
            if record.get("status") == "ok":
                rec_model = str(record["model_id"])
                rec_cond = str(record["condition"])
                rec_hash = str(record.get("prompt_sha256") or "")
                if (
                    model_id is not None
                    and expected_prompt_hashes is not None
                    and rec_model == model_id
                    and rec_cond in expected_prompt_hashes
                    and rec_hash != expected_prompt_hashes[rec_cond]
                ):
                    raise PromptHashMismatchError(
                        f"Prompt version mismatch in {out_path} for model='{model_id}', "
                        f"condition='{rec_cond}': existing ok record has prompt_sha256={rec_hash}, "
                        f"current prompt_sha256={expected_prompt_hashes[rec_cond]}. "
                        "Use a new --out file to avoid mixing prompt versions."
                    )
                completed.add(
                    (
                        rec_model,
                        rec_cond,
                        rec_hash,
                        int(record["replication_idx"]),
                        str(record["image_id"]),
                    )
                )
    return completed


def build_schedule(
    manifest_rows: list[dict[str, Any]],
    conditions: list[str],
    replication_indices: list[int],
    seed: int,
) -> list[dict[str, Any]]:
    """Build deterministic per-(condition, replication) shuffled call schedule."""
    tasks: list[dict[str, Any]] = []
    for condition in conditions:
        for replication_idx in replication_indices:
            ordered = list(manifest_rows)
            rng = random.Random(f"{seed}_{condition}_{replication_idx}")
            rng.shuffle(ordered)
            for presentation_order_idx, row in enumerate(ordered, start=1):
                tasks.append(
                    {
                        "condition": condition,
                        "replication_idx": replication_idx,
                        "presentation_order_idx": presentation_order_idx,
                        "row": row,
                    }
                )
    return tasks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run stateless VLM affective rating collection on OASIS images."
    )
    parser.add_argument("--provider", choices=["google", "openrouter"], required=True)
    parser.add_argument("--model", required=True, help="Exact API model ID string.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifests/manifest_pilot50.csv"),
        help="Path to manifest CSV (default: manifests/manifest_pilot50.csv).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/images"),
        help="Directory containing OASIS .jpg images (default: data/images).",
    )
    parser.add_argument(
        "--conditions",
        default="W0,W1",
        help="Comma-separated conditions (default: W0,W1).",
    )
    parser.add_argument(
        "--replications",
        type=int,
        default=4,
        help="Number of replications per condition (default: 4).",
    )
    parser.add_argument(
        "--only-replications",
        default=None,
        help="Optional comma-separated replication indices (e.g., '1,2,3' or '4').",
    )
    parser.add_argument("--researcher", required=True, help="Researcher name for audit log.")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to append-only .jsonl output file.",
    )
    parser.add_argument(
        "--temp",
        default="0.3",
        help="Sampling temperature (float, or 'none'/'default' to omit; default: 0.3).",
    )
    parser.add_argument(
        "--top-p",
        default="0.95",
        help="Top-p nucleus sampling (float, or 'none'/'default' to omit; default: 0.95).",
    )
    parser.add_argument(
        "--openrouter-provider",
        default=None,
        help="Optional comma-separated OpenRouter provider slugs to pin (e.g., 'alibaba').",
    )
    parser.add_argument(
        "--openrouter-reasoning-effort",
        choices=["none", "minimal", "low", "medium", "high", "xhigh"],
        default=None,
        help="Optional OpenRouter reasoning effort level (e.g., 'none' to disable hidden reasoning).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for order shuffling (default: 42).")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of manifest images (for smoke tests).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Seconds to sleep between API calls (default: 0.2).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (model_id, condition, prompt_sha256, replication_idx, image_id) already logged with status=='ok'.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print execution plan and prompt hashes without calling any API.",
    )
    return parser.parse_args(argv)


def _parse_optional_float(raw: str | float | None) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    cleaned = raw.strip().lower()
    if cleaned in {"none", "default"}:
        return None
    return float(raw)


def _parse_provider_list(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items or None


def uses_google_server_default_sampling(provider: str, model_id: str) -> bool:
    """Return True for Gemini 3.5+ / 4 models that ignore custom temperature/top_p."""
    normalized = model_id.strip().lower().removeprefix("models/")
    return provider == "google" and normalized.startswith(("gemini-3.5", "gemini-4"))


def resolve_sampling_params(
    provider: str,
    model_id: str,
    raw_temp: str | float | None,
    raw_top_p: str | float | None,
) -> tuple[float | None, float | None, str, str | None]:
    """Resolve effective (temperature, top_p, sampling_mode, notice)."""
    if uses_google_server_default_sampling(provider, model_id):
        notice = (
            f"Notice: {model_id} uses fixed server-default sampling; "
            "omitting temperature and top_p (logging temperature=null, top_p=null, "
            "sampling_mode='server_default')."
        )
        return None, None, "server_default", notice

    temp = _parse_optional_float(raw_temp)
    top_p = _parse_optional_float(raw_top_p)
    if temp is None and top_p is None:
        notice = (
            "Notice: --temp and --top-p set to none/default; "
            "omitting temperature and top_p (logging temperature=null, top_p=null, "
            "sampling_mode='server_default')."
        )
        return None, None, "server_default", notice
    if temp is None or top_p is None:
        return temp, top_p, "server_default", (
            "Notice: partial server-default sampling "
            f"(temperature={temp}, top_p={top_p}, sampling_mode='server_default')."
        )
    return temp, top_p, "custom", None


def run_collection(
    args: argparse.Namespace,
    client_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Execute or dry-run the collection schedule; returns summary counts."""
    conditions = _parse_conditions(args.conditions)
    replication_indices = _parse_replications(args.replications, args.only_replications)
    manifest_rows = load_manifest(args.manifest, limit=args.limit)
    effective_temp, effective_top_p, sampling_mode, sampling_notice = resolve_sampling_params(
        args.provider,
        args.model,
        args.temp,
        args.top_p,
    )
    openrouter_provider_order = _parse_provider_list(getattr(args, "openrouter_provider", None))
    openrouter_provider_requested = (
        ",".join(openrouter_provider_order) if openrouter_provider_order else None
    )
    reasoning_effort_requested = (
        getattr(args, "openrouter_reasoning_effort", None)
        if args.provider == "openrouter"
        else None
    )

    if sampling_notice:
        print(sampling_notice)

    prompt_hashes = {
        cond: get_prompt_hash(SYSTEM_PROMPT, CONDITION_PROMPTS[cond]) for cond in conditions
    }
    all_tasks = build_schedule(manifest_rows, conditions, replication_indices, args.seed)

    completed_keys = (
        load_completed_keys(
            args.out,
            model_id=args.model,
            expected_prompt_hashes=prompt_hashes,
        )
        if args.resume
        else set()
    )
    remaining_tasks = [
        task
        for task in all_tasks
        if (
            args.model,
            task["condition"],
            prompt_hashes[task["condition"]],
            task["replication_idx"],
            str(task["row"]["image_id"]),
        )
        not in completed_keys
    ]
    skipped_count = len(all_tasks) - len(remaining_tasks)

    if args.dry_run:
        print("=== DRY RUN EXECUTION PLAN ===")
        print(f"Provider:        {args.provider}")
        print(f"Model:           {args.model}")
        print(f"Researcher:      {args.researcher}")
        print(f"Manifest:        {args.manifest} ({len(manifest_rows)} images)")
        print(f"Images dir:      {args.images_dir}")
        print(f"Conditions:      {','.join(conditions)}")
        print(f"Replications:    {replication_indices}")
        print(
            f"Params:          sampling_mode={sampling_mode}, temp={effective_temp}, "
            f"top_p={effective_top_p}, seed={args.seed}, sleep={args.sleep}s"
        )
        if args.provider == "openrouter":
            print(f"OpenRouter pin:  {openrouter_provider_requested or 'auto (require_parameters=True)'}")
            if reasoning_effort_requested is not None:
                print(f"Reasoning eff:   {reasoning_effort_requested}")
        print(f"Output JSONL:    {args.out} (resume={args.resume})")
        print(f"Total planned:   {len(all_tasks)}")
        print(f"Already ok skip: {skipped_count}")
        print(f"Remaining calls: {len(remaining_tasks)}")
        print("Prompt SHA-256 hashes:")
        for cond, digest in prompt_hashes.items():
            print(f"  {cond}: {digest}")
        if remaining_tasks:
            sample = remaining_tasks[0]
            print(
                "Sample first request: "
                f"condition={sample['condition']}, rep={sample['replication_idx']}, "
                f"order={sample['presentation_order_idx']}, image_id={sample['row']['image_id']}, "
                f"filename={sample['row']['filename']}"
            )
        return {
            "total_planned": len(all_tasks),
            "skipped": skipped_count,
            "remaining": len(remaining_tasks),
            "executed": 0,
        }

    caller = client_fn or PROVIDER_CLIENTS[args.provider]
    run_batch_id = str(uuid.uuid4())
    args.out.parent.mkdir(parents=True, exist_ok=True)

    executed = 0
    with args.out.open("a", encoding="utf-8") as out_handle:
        for idx, task in enumerate(
            tqdm(remaining_tasks, desc=f"{args.provider}:{args.model}", unit="call")
        ):
            condition = task["condition"]
            row = task["row"]
            image_path = args.images_dir / row["filename"]
            schema_cls = CONDITION_SCHEMAS[condition]
            user_prompt = CONDITION_PROMPTS[condition]

            call_kwargs: dict[str, Any] = {
                "model_id": args.model,
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "image_path": image_path,
                "schema_cls": schema_cls,
                "temperature": effective_temp,
                "top_p": effective_top_p,
            }
            if args.provider == "openrouter":
                call_kwargs["provider_order"] = openrouter_provider_order
                if reasoning_effort_requested is not None:
                    call_kwargs["reasoning_effort"] = reasoning_effort_requested

            result = caller(**call_kwargs)

            status = result["status"]
            error_message = result.get("error_message")
            raw_text = result.get("raw_text")
            parsed_output: dict[str, Any] | None = None

            if status == "ok":
                if not raw_text:
                    status = "schema_error"
                    error_message = "Empty response text from model"
                else:
                    try:
                        validated = schema_cls.model_validate_json(raw_text)
                        parsed_output = validated.model_dump()
                    except (ValidationError, ValueError) as exc:
                        status = "schema_error"
                        error_message = f"{type(exc).__name__}: {exc}"

            now_utc = datetime.now(timezone.utc)
            record = {
                "run_batch_id": run_batch_id,
                "researcher_name": args.researcher,
                "timestamp_utc": now_utc.isoformat(),
                "calendar_date": now_utc.date().isoformat(),
                "provider": args.provider,
                "model_id": args.model,
                "model_version_returned": result.get("model_version_returned"),
                "condition": condition,
                "prompt_sha256": prompt_hashes[condition],
                "replication_idx": task["replication_idx"],
                "presentation_order_idx": task["presentation_order_idx"],
                "random_seed": args.seed,
                "sampling_mode": sampling_mode,
                "temperature": effective_temp,
                "top_p": effective_top_p,
                "openrouter_provider_requested": openrouter_provider_requested,
                "openrouter_provider_returned": result.get("openrouter_provider_returned"),
                "reasoning_effort_requested": reasoning_effort_requested,
                "image_id": row["image_id"],
                "filename": row["filename"],
                "stratum": row["stratum"],
                "is_ambiguous": row["is_ambiguous"],
                "oasis_valence_mean": row["oasis_valence_mean"],
                "oasis_valence_sd": row["oasis_valence_sd"],
                "oasis_arousal_mean": row["oasis_arousal_mean"],
                "oasis_arousal_sd": row["oasis_arousal_sd"],
                "status": status,
                "error_message": error_message,
                "raw_response_text": raw_text,
                "parsed_output": parsed_output,
                "latency_ms": result.get("latency_ms"),
                "prompt_tokens": result.get("prompt_tokens"),
                "completion_tokens": result.get("completion_tokens"),
                "thinking_tokens": result.get("thinking_tokens"),
                "schema_fallback_used": result.get("schema_fallback_used", False),
            }

            out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_handle.flush()
            executed += 1

            if args.sleep > 0 and idx < len(remaining_tasks) - 1:
                time.sleep(args.sleep)

    return {
        "total_planned": len(all_tasks),
        "skipped": skipped_count,
        "remaining": len(remaining_tasks),
        "executed": executed,
    }


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parse_args(argv)
    try:
        summary = run_collection(args)
    except PromptHashMismatchError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if not args.dry_run:
        print(
            f"Collection finished: executed={summary['executed']}, "
            f"skipped={summary['skipped']}, total_planned={summary['total_planned']}"
        )


if __name__ == "__main__":
    main()
