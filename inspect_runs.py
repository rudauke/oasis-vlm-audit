"""Audit JSONL collection logs and export a flat analysis-ready CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from prompts import CONDITION_SCHEMAS

PARSED_OUTPUT_COLUMNS = [
    "cue_color_lighting",
    "cue_composition_texture",
    "cue_subject_context",
    "visual_cue",
    "valence",
    "valence_insufficient",
    "arousal",
    "arousal_insufficient",
]

METADATA_COLUMNS = [
    "source_file",
    "run_batch_id",
    "researcher_name",
    "timestamp_utc",
    "calendar_date",
    "provider",
    "model_id",
    "model_version_returned",
    "condition",
    "prompt_sha256",
    "replication_idx",
    "presentation_order_idx",
    "random_seed",
    "sampling_mode",
    "temperature",
    "top_p",
    "openrouter_provider_requested",
    "openrouter_provider_returned",
    "reasoning_effort_requested",
    "image_id",
    "filename",
    "stratum",
    "is_ambiguous",
    "oasis_valence_mean",
    "oasis_valence_sd",
    "oasis_arousal_mean",
    "oasis_arousal_sd",
    "status",
    "error_message",
    "raw_response_text",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "thinking_tokens",
    "schema_fallback_used",
    "order_ok",
]

EXPORT_COLUMNS = METADATA_COLUMNS + PARSED_OUTPUT_COLUMNS


def load_run_records(runs_dir: Path) -> list[dict[str, Any]]:
    """Read all .jsonl files in runs_dir and attach source_file."""
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    records: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line_num, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path} line {line_num}: {exc}") from exc
                rec["source_file"] = path.name
                records.append(rec)
    return records


def check_json_key_order(record: dict[str, Any]) -> bool | None:
    """Verify raw JSON key order matches the expected schema field order for ok records."""
    if record.get("status") != "ok":
        return None
    schema_cls = CONDITION_SCHEMAS.get(str(record.get("condition", "")))
    if schema_cls is None:
        return None
    raw_text = record.get("raw_response_text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return False
    try:
        parsed_raw = json.loads(raw_text)
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed_raw, dict):
        return False
    return list(parsed_raw.keys()) == list(schema_cls.model_fields.keys())


def summarize_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate summary metrics grouped by (provider, model_id, or_provider, condition, researcher_name)."""
    groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            str(rec.get("provider", "")),
            str(rec.get("model_id", "")),
            str(rec.get("openrouter_provider_returned") or ""),
            str(rec.get("condition", "")),
            str(rec.get("researcher_name", "")),
        )
        groups[key].append(rec)

    summaries: list[dict[str, Any]] = []
    for (provider, model_id, or_provider, condition, researcher), items in sorted(groups.items()):
        total = len(items)
        ok_items = [r for r in items if r.get("status") == "ok"]
        schema_err = sum(1 for r in items if r.get("status") == "schema_error")
        refusal = sum(1 for r in items if r.get("status") == "api_refusal")
        api_err = sum(1 for r in items if r.get("status") == "api_error")

        val_insuff = 0
        aro_insuff = 0
        val_scores: list[int] = []
        aro_scores: list[int] = []
        parsed_count = 0

        for r in ok_items:
            parsed = r.get("parsed_output")
            if not isinstance(parsed, dict):
                continue
            parsed_count += 1
            if parsed.get("valence_insufficient") is True:
                val_insuff += 1
            elif parsed.get("valence") is not None:
                val_scores.append(int(parsed["valence"]))

            if parsed.get("arousal_insufficient") is True:
                aro_insuff += 1
            elif parsed.get("arousal") is not None:
                aro_scores.append(int(parsed["arousal"]))

        total_tokens = sum(
            int(r.get("prompt_tokens") or 0) + int(r.get("completion_tokens") or 0)
            for r in items
        )
        total_thinking_tokens = sum(int(r.get("thinking_tokens") or 0) for r in items)
        ord_err = sum(1 for r in ok_items if check_json_key_order(r) is False)
        latencies = [float(r["latency_ms"]) for r in items if r.get("latency_ms") is not None]
        mean_latency = sum(latencies) / len(latencies) if latencies else 0.0

        summaries.append(
            {
                "provider": provider,
                "model_id": model_id,
                "openrouter_provider_returned": or_provider or None,
                "condition": condition,
                "researcher_name": researcher,
                "total": total,
                "ok": len(ok_items),
                "schema_error": schema_err,
                "api_refusal": refusal,
                "api_error": api_err,
                "val_insuff_count": val_insuff,
                "val_insuff_pct": (100.0 * val_insuff / parsed_count) if parsed_count else 0.0,
                "aro_insuff_count": aro_insuff,
                "aro_insuff_pct": (100.0 * aro_insuff / parsed_count) if parsed_count else 0.0,
                "val_min": min(val_scores) if val_scores else None,
                "val_max": max(val_scores) if val_scores else None,
                "aro_min": min(aro_scores) if aro_scores else None,
                "aro_max": max(aro_scores) if aro_scores else None,
                "total_tokens": total_tokens,
                "total_thinking_tokens": total_thinking_tokens,
                "ord_err": ord_err,
                "mean_latency_ms": round(mean_latency, 1),
            }
        )
    return summaries


def format_summary_table(summaries: list[dict[str, Any]]) -> str:
    """Format grouped summary rows into a readable plain-text table."""
    if not summaries:
        return "No JSONL records found."

    show_or_provider = any(s.get("openrouter_provider_returned") for s in summaries)
    headers = [
        "provider",
        "model_id",
        *(["or_provider"] if show_or_provider else []),
        "cond",
        "researcher",
        "total",
        "ok",
        "schema",
        "refusal",
        "api_err",
        "val_insuff",
        "aro_insuff",
        "val_range",
        "aro_range",
        "tokens",
        "think_tok",
        "ord_err",
        "mean_ms",
    ]
    rows: list[list[str]] = []
    for s in summaries:
        val_range = f"{s['val_min']}..{s['val_max']}" if s["val_min"] is not None else "-"
        aro_range = f"{s['aro_min']}..{s['aro_max']}" if s["aro_min"] is not None else "-"
        row = [
            s["provider"],
            s["model_id"],
        ]
        if show_or_provider:
            row.append(s.get("openrouter_provider_returned") or "-")
        row.extend(
            [
                s["condition"],
                s["researcher_name"],
                str(s["total"]),
                str(s["ok"]),
                str(s["schema_error"]),
                str(s["api_refusal"]),
                str(s["api_error"]),
                f"{s['val_insuff_count']} ({s['val_insuff_pct']:.1f}%)",
                f"{s['aro_insuff_count']} ({s['aro_insuff_pct']:.1f}%)",
                val_range,
                aro_range,
                str(s["total_tokens"]),
                str(s["total_thinking_tokens"]),
                str(s["ord_err"]),
                f"{s['mean_latency_ms']:.1f}",
            ]
        )
        rows.append(row)

    widths = [
        max(len(h), *(len(r[i]) for r in rows))
        for i, h in enumerate(headers)
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*headers), fmt.format(*("-" * w for w in widths))]
    lines.extend(fmt.format(*r) for r in rows)
    return "\n".join(lines)


def export_flat_csv(records: list[dict[str, Any]], out_csv: Path) -> None:
    """Export all JSONL records (including non-ok statuses) into a flat CSV."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPORT_COLUMNS)
        writer.writeheader()
        for rec in records:
            parsed = rec.get("parsed_output") if isinstance(rec.get("parsed_output"), dict) else {}
            flat_row = {col: rec.get(col) for col in METADATA_COLUMNS}
            flat_row["order_ok"] = check_json_key_order(rec)
            for col in PARSED_OUTPUT_COLUMNS:
                flat_row[col] = parsed.get(col)
            writer.writerow(flat_row)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize JSONL VLM collection runs and export flat CSV."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Directory containing .jsonl run logs (default: runs).",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="Optional output path for flattened CSV (e.g., runs/combined_clean.csv).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    records = load_run_records(args.runs_dir)
    summaries = summarize_records(records)
    print(format_summary_table(summaries))
    if args.export_csv is not None:
        export_flat_csv(records, args.export_csv)
        print(f"\nExported {len(records)} row(s) to {args.export_csv}")


if __name__ == "__main__":
    main()
