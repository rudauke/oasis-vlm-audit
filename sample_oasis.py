"""Deterministic stratified sampler for the OASIS affective image dataset."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

MANIFEST_COLUMNS = [
    "image_id",
    "filename",
    "theme",
    "category",
    "stratum",
    "is_ambiguous",
    "oasis_valence_mean",
    "oasis_valence_sd",
    "oasis_arousal_mean",
    "oasis_arousal_sd",
]

EXCLUDED_COLUMNS = [
    "image_id",
    "filename",
    "theme",
    "category",
    "matched_rule",
    "oasis_valence_mean",
    "oasis_valence_sd",
    "oasis_arousal_mean",
    "oasis_arousal_sd",
]

REQUIRED_COLUMNS = (
    "theme",
    "category",
    "valence_mean",
    "valence_sd",
    "arousal_mean",
    "arousal_sd",
)

AMBIGUOUS_COUNT = 8
TERTILE_SAMPLE_COUNT = 14
TERTILE_NAMES = ("low_valence", "mid_valence", "high_valence")


def _build_image_lookup(images_dir: Path) -> dict[str, str]:
    """Map lowercased filenames in images_dir to their actual on-disk names."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    lookup: dict[str, str] = {}
    for entry in sorted(images_dir.iterdir(), key=lambda p: p.name):
        if entry.is_file():
            lookup.setdefault(entry.name.lower(), entry.name)
    return lookup


def _resolve_image_filename(theme: str, images_dir: Path, lookup: dict[str, str]) -> str | None:
    """Resolve <Theme>.jpg with exact match first, then case-insensitive fallback."""
    expected = f"{theme}.jpg"
    if (images_dir / expected).is_file():
        return expected
    return lookup.get(expected.lower())


def load_oasis_rows(oasis_csv: Path, images_dir: Path) -> list[dict]:
    """Load OASIS CSV rows and keep only entries with matching image files."""
    if not oasis_csv.is_file():
        raise FileNotFoundError(f"OASIS CSV not found: {oasis_csv}")

    image_lookup = _build_image_lookup(images_dir)
    valid_rows: list[dict] = []
    missing_count = 0

    with oasis_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"OASIS CSV has no header row: {oasis_csv}")

        normalized_fields = [name.strip().lower() for name in reader.fieldnames]
        for required in REQUIRED_COLUMNS:
            if required not in normalized_fields:
                raise ValueError(
                    f"Missing required column '{required}' in {oasis_csv}. "
                    f"Found: {reader.fieldnames}"
                )

        for row_idx, raw_row in enumerate(reader, start=1):
            norm_row = {
                (k.strip().lower() if k is not None else ""): (v.strip() if v is not None else "")
                for k, v in raw_row.items()
            }
            theme = norm_row["theme"]
            if not theme:
                continue

            filename = _resolve_image_filename(theme, images_dir, image_lookup)
            if filename is None:
                missing_count += 1
                continue

            image_id = norm_row.get("image_id") or norm_row.get("id") or norm_row.get("") or f"I{row_idx}"
            valid_rows.append(
                {
                    "image_id": image_id,
                    "filename": filename,
                    "theme": theme,
                    "category": norm_row["category"],
                    "oasis_valence_mean": float(norm_row["valence_mean"]),
                    "oasis_valence_sd": float(norm_row["valence_sd"]),
                    "oasis_arousal_mean": float(norm_row["arousal_mean"]),
                    "oasis_arousal_sd": float(norm_row["arousal_sd"]),
                }
            )

    if missing_count:
        print(f"Warning: skipped {missing_count} OASIS row(s) with no matching .jpg in {images_dir}")

    return valid_rows


def _assign_strata(rows: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    """Label top-8 Valence_SD as ambiguous_high_sd and split remainder into 3 tertiles."""
    if len(rows) < AMBIGUOUS_COUNT:
        raise ValueError(
            f"Need at least {AMBIGUOUS_COUNT} valid images to select ambiguous controls; found {len(rows)}"
        )

    by_sd = sorted(rows, key=lambda r: (-r["oasis_valence_sd"], r["image_id"]))
    ambiguous = []
    for row in by_sd[:AMBIGUOUS_COUNT]:
        item = dict(row)
        item["stratum"] = "ambiguous_high_sd"
        item["is_ambiguous"] = True
        ambiguous.append(item)

    remaining = sorted(by_sd[AMBIGUOUS_COUNT:], key=lambda r: (r["oasis_valence_mean"], r["image_id"]))
    q, r = divmod(len(remaining), 3)
    tertiles: dict[str, list[dict]] = {}
    offset = 0
    for idx, name in enumerate(TERTILE_NAMES):
        size = q + (1 if idx < r else 0)
        chunk = []
        for row in remaining[offset : offset + size]:
            item = dict(row)
            item["stratum"] = name
            item["is_ambiguous"] = False
            chunk.append(item)
        tertiles[name] = chunk
        offset += size

    return ambiguous, tertiles


def build_manifest(rows: list[dict], mode: str, seed: int = 42) -> list[dict]:
    """Build either the 50-image stratified pilot manifest or the full manifest."""
    ambiguous, tertiles = _assign_strata(rows)

    if mode == "pilot50":
        rng = random.Random(seed)
        selected: list[dict] = list(ambiguous)
        for name in TERTILE_NAMES:
            pool = tertiles[name]
            if len(pool) < TERTILE_SAMPLE_COUNT:
                raise ValueError(
                    f"Tertile '{name}' has only {len(pool)} images; need {TERTILE_SAMPLE_COUNT}"
                )
            selected.extend(rng.sample(pool, TERTILE_SAMPLE_COUNT))
        return selected

    if mode == "full":
        all_rows: list[dict] = list(ambiguous)
        for name in TERTILE_NAMES:
            all_rows.extend(tertiles[name])
        return all_rows

    raise ValueError(f"Unsupported mode: {mode}")


def write_manifest(rows: list[dict], out_path: Path) -> None:
    """Write manifest rows to CSV with the canonical column order."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in MANIFEST_COLUMNS})


def load_exclusion_rules(
    exclude_prefixes: str | None = None,
    exclude_file: Path | None = None,
) -> list[str]:
    """Load case-insensitive theme exclusion rules from CLI prefixes and/or a file."""
    raw_rules: list[str] = []
    if exclude_prefixes:
        for item in exclude_prefixes.split(","):
            cleaned = item.strip()
            if cleaned:
                raw_rules.append(cleaned)

    if exclude_file is not None:
        if not exclude_file.is_file():
            raise FileNotFoundError(f"Exclusion file not found: {exclude_file}")
        for line in exclude_file.read_text(encoding="utf-8").splitlines():
            stripped = line.split("#", 1)[0].strip()
            if stripped:
                raw_rules.append(stripped)

    deduped: list[str] = []
    seen: set[str] = set()
    for rule in raw_rules:
        key = rule.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(rule)
    return deduped


def filter_excluded_rows(
    rows: list[dict],
    rules: list[str],
) -> tuple[list[dict], list[dict]]:
    """Filter out rows whose theme matches any exclusion prefix (case-insensitive)."""
    if not rules:
        return list(rows), []

    kept: list[dict] = []
    excluded: list[dict] = []
    lowered_rules = [(rule, rule.lower()) for rule in rules]

    for row in rows:
        theme_lower = row["theme"].lower()
        matched_rule: str | None = None
        for orig_rule, rule_lower in lowered_rules:
            if theme_lower.startswith(rule_lower):
                matched_rule = orig_rule
                break
        if matched_rule is not None:
            item = dict(row)
            item["matched_rule"] = matched_rule
            excluded.append(item)
        else:
            kept.append(row)

    excluded.sort(key=lambda r: r["image_id"])
    return kept, excluded


def write_excluded_audit(rows: list[dict], out_path: Path) -> None:
    """Write excluded images audit CSV with the matched exclusion rule."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXCLUDED_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in EXCLUDED_COLUMNS})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic stratified sampler for OASIS affective images."
    )
    parser.add_argument(
        "--mode",
        choices=["pilot50", "full"],
        required=True,
        help="Sampling mode: 'pilot50' (50 stratified images) or 'full' (all valid images).",
    )
    parser.add_argument(
        "--oasis-csv",
        type=Path,
        default=Path("data/OASIS.csv"),
        help="Path to OASIS.csv (default: data/OASIS.csv).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/images"),
        help="Directory containing OASIS .jpg images (default: data/images).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("manifests"),
        help="Output directory for generated manifest CSV (default: manifests).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for pilot50 sampling (default: 42).",
    )
    parser.add_argument(
        "--exclude-prefixes",
        default=None,
        help="Optional comma-separated case-insensitive theme prefixes to exclude (e.g., 'nude,bdsm').",
    )
    parser.add_argument(
        "--exclude-file",
        type=Path,
        default=None,
        help="Optional path to a plain-text file with one theme prefix/exact theme per line (# comments ignored).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    valid_rows = load_oasis_rows(args.oasis_csv, args.images_dir)
    rules = load_exclusion_rules(args.exclude_prefixes, args.exclude_file)
    kept_rows, excluded_rows = filter_excluded_rows(valid_rows, rules)

    if excluded_rows:
        excluded_path = args.out_dir / f"excluded_{args.mode}.csv"
        write_excluded_audit(excluded_rows, excluded_path)
        print(f"Excluded {len(excluded_rows)} image(s); audit log written to {excluded_path}")

    manifest_rows = build_manifest(kept_rows, mode=args.mode, seed=args.seed)
    out_name = "manifest_pilot50.csv" if args.mode == "pilot50" else "manifest_full.csv"
    out_path = args.out_dir / out_name
    write_manifest(manifest_rows, out_path)
    print(f"Wrote {len(manifest_rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
