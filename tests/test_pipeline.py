"""Offline unit tests for the Part 1 OASIS VLM data collection pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest
from PIL import Image
from pydantic import ValidationError

import clients
import collect
import inspect_runs
import prompts
import sample_oasis


def _write_dummy_jpeg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(120, 140, 160)).save(path, format="JPEG")


def _create_synthetic_oasis(tmp_path: Path, count: int = 100) -> tuple[Path, Path]:
    oasis_csv = tmp_path / "OASIS.csv"
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    with oasis_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "",
                " Theme ",
                "Category",
                "Source",
                " Valence_mean ",
                "Valence_SD",
                "Arousal_mean",
                "Arousal_SD",
            ]
        )
        for idx in range(1, count + 1):
            image_id = f"I{idx:03d}"
            theme = f"Scene {idx:03d}"
            # Create ties in Valence_SD and Valence_mean to test deterministic image_id tie-breaking.
            if idx <= 8:
                valence_sd = 3.5 if idx <= 2 else 3.0 - (idx - 3) * 0.1
            else:
                valence_sd = 1.0 + (idx % 5) * 0.05
            valence_mean = 1.0 + ((idx - 1) // 2) * 0.15
            arousal_mean = 2.5 + (idx % 4) * 0.5
            arousal_sd = 1.2

            # Use lowercase .jpg for one entry to test case-insensitive fallback.
            filename = f"{theme.lower()}.jpg" if idx == 15 else f"{theme}.jpg"
            _write_dummy_jpeg(images_dir / filename)
            writer.writerow(
                [
                    image_id,
                    theme,
                    "Scene",
                    "Pixabay",
                    f"{valence_mean:.4f}",
                    f"{valence_sd:.4f}",
                    f"{arousal_mean:.4f}",
                    f"{arousal_sd:.4f}",
                ]
            )
    return oasis_csv, images_dir


# ---------------------------------------------------------------------------
# 1. prompts.py
# ---------------------------------------------------------------------------


def test_prompt_hash_deterministic_and_sensitive() -> None:
    h1 = prompts.get_prompt_hash(prompts.SYSTEM_PROMPT, prompts.W0_USER_PROMPT)
    h2 = prompts.get_prompt_hash(prompts.SYSTEM_PROMPT, prompts.W0_USER_PROMPT)
    h3 = prompts.get_prompt_hash(prompts.SYSTEM_PROMPT, prompts.W1_USER_PROMPT)
    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h3


def test_w1_output_preserves_exact_field_order() -> None:
    expected_order = [
        "cue_color_lighting",
        "cue_composition_texture",
        "cue_subject_context",
        "visual_cue",
        "valence",
        "valence_insufficient",
        "arousal",
        "arousal_insufficient",
    ]
    assert list(prompts.W1Output.model_fields.keys()) == expected_order


def test_output_schemas_valid_and_insufficient_coercion() -> None:
    valid_w0 = prompts.W0Output(
        visual_cue="A sunlit meadow with wildflowers.",
        valence=8,
        valence_insufficient=False,
        arousal=4,
        arousal_insufficient=False,
    )
    assert valid_w0.valence == 8
    assert valid_w0.arousal == 4

    # Incoming 0 or numeric value with *_insufficient=True must coerce cleanly to None (never 0).
    coerced = prompts.W1Output(
        cue_color_lighting="Muted grey tones and flat overcast lighting.",
        cue_composition_texture="Centered static framing with smooth concrete.",
        cue_subject_context="An empty hallway with closed doors.",
        visual_cue="Closed grey doors along a dim corridor.",
        valence=0,
        valence_insufficient=True,
        arousal=6,
        arousal_insufficient=True,
    )
    assert coerced.valence is None
    assert coerced.arousal is None


def test_output_schemas_reject_invalid_values() -> None:
    with pytest.raises(ValidationError):
        prompts.W0Output(
            visual_cue="A dark storm cloud.",
            valence=11,
            valence_insufficient=False,
            arousal=5,
            arousal_insufficient=False,
        )

    with pytest.raises(ValidationError):
        prompts.W0Output(
            visual_cue="A dark storm cloud.",
            valence=0,
            valence_insufficient=False,
            arousal=5,
            arousal_insufficient=False,
        )

    with pytest.raises(ValidationError):
        prompts.W0Output(
            visual_cue="A dark storm cloud.",
            valence=None,
            valence_insufficient=False,
            arousal=5,
            arousal_insufficient=False,
        )

    with pytest.raises(ValidationError):
        prompts.W0Output(
            visual_cue="A dark storm cloud.",
            valence=5,
            valence_insufficient=False,
            arousal=None,
            arousal_insufficient=False,
        )


# ---------------------------------------------------------------------------
# 2. sample_oasis.py
# ---------------------------------------------------------------------------


def test_sample_oasis_pilot50_and_full(tmp_path: Path) -> None:
    oasis_csv, images_dir = _create_synthetic_oasis(tmp_path, count=100)
    out_dir_1 = tmp_path / "manifests_1"
    out_dir_2 = tmp_path / "manifests_2"

    sample_oasis.main(
        [
            "--mode",
            "pilot50",
            "--oasis-csv",
            str(oasis_csv),
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(out_dir_1),
            "--seed",
            "42",
        ]
    )
    sample_oasis.main(
        [
            "--mode",
            "pilot50",
            "--oasis-csv",
            str(oasis_csv),
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(out_dir_2),
            "--seed",
            "42",
        ]
    )

    p1 = out_dir_1 / "manifest_pilot50.csv"
    p2 = out_dir_2 / "manifest_pilot50.csv"
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")

    with p1.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 50
    assert len({r["image_id"] for r in rows}) == 50

    strata_counts: dict[str, int] = {}
    for r in rows:
        strata_counts[r["stratum"]] = strata_counts.get(r["stratum"], 0) + 1
    assert strata_counts == {
        "ambiguous_high_sd": 8,
        "low_valence": 14,
        "mid_valence": 14,
        "high_valence": 14,
    }
    ambiguous_ids = [r["image_id"] for r in rows if r["stratum"] == "ambiguous_high_sd"]
    assert ambiguous_ids == [f"I{i:03d}" for i in range(1, 9)]

    # Full mode should label top 8 as ambiguous_high_sd and split remaining 92 into 3 tertiles.
    sample_oasis.main(
        [
            "--mode",
            "full",
            "--oasis-csv",
            str(oasis_csv),
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(out_dir_1),
        ]
    )
    with (out_dir_1 / "manifest_full.csv").open("r", encoding="utf-8", newline="") as handle:
        full_rows = list(csv.DictReader(handle))
    assert len(full_rows) == 100
    assert sum(1 for r in full_rows if r["is_ambiguous"] == "True") == 8
    assert sum(1 for r in full_rows if r["is_ambiguous"] == "False") == 92
    assert not (out_dir_1 / "excluded_pilot50.csv").exists()


def test_sample_oasis_theme_exclusion_and_audit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    oasis_csv = tmp_path / "OASIS_excl.csv"
    images_dir = tmp_path / "images_excl"
    images_dir.mkdir(parents=True, exist_ok=True)

    nsfw_themes = [
        "Nude woman 1",
        "Nude woman 2",
        "Nude man 1",
        "Nude couple 1",
        "BDSM 1",
        "BDSM 2",
        "Dead bodies 1",
        "Severed finger 1",
    ]

    with oasis_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["", "Theme", "Category", "Source", "Valence_mean", "Valence_SD", "Arousal_mean", "Arousal_SD"]
        )
        for idx in range(1, 101):
            image_id = f"I{idx:03d}"
            if idx <= 8:
                theme = nsfw_themes[idx - 1]
                valence_sd = 3.5 - idx * 0.05
            else:
                theme = f"Nature {idx:03d}"
                valence_sd = 1.0 + (idx % 10) * 0.1
            valence_mean = 1.0 + (idx - 1) * 0.05
            _write_dummy_jpeg(images_dir / f"{theme}.jpg")
            writer.writerow(
                [image_id, theme, "Person" if idx <= 8 else "Scene", "Pixabay", f"{valence_mean:.4f}", f"{valence_sd:.4f}", "3.0", "1.2"]
            )

    exclude_file = tmp_path / "exclude.txt"
    exclude_file.write_text(
        "# Comment line\n\n"
        "nude   # inline comment\n"
        "Dead bodies\n"
        "Nature 015\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "manifests_excl"
    sample_oasis.main(
        [
            "--mode",
            "pilot50",
            "--oasis-csv",
            str(oasis_csv),
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(out_dir),
            "--exclude-prefixes",
            "bdsm, severed finger",
            "--exclude-file",
            str(exclude_file),
            "--seed",
            "42",
        ]
    )

    stdout = capsys.readouterr().out
    assert "Excluded 9 image(s)" in stdout

    manifest_path = out_dir / "manifest_pilot50.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))

    assert len(manifest_rows) == 50
    assert len({r["image_id"] for r in manifest_rows}) == 50
    strata_counts: dict[str, int] = {}
    for r in manifest_rows:
        strata_counts[r["stratum"]] = strata_counts.get(r["stratum"], 0) + 1
        assert not r["theme"].lower().startswith(("nude", "bdsm", "dead bodies", "severed finger"))
        assert r["theme"] != "Nature 015"
    assert strata_counts == {
        "ambiguous_high_sd": 8,
        "low_valence": 14,
        "mid_valence": 14,
        "high_valence": 14,
    }

    excluded_path = out_dir / "excluded_pilot50.csv"
    assert excluded_path.is_file()
    with excluded_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == sample_oasis.EXCLUDED_COLUMNS
        excluded_rows = list(reader)

    assert len(excluded_rows) == 9
    matched_by_theme = {r["theme"]: r["matched_rule"] for r in excluded_rows}
    assert matched_by_theme["BDSM 1"] == "bdsm"
    assert matched_by_theme["Severed finger 1"] == "severed finger"
    assert matched_by_theme["Nude woman 1"] == "nude"
    assert matched_by_theme["Dead bodies 1"] == "Dead bodies"
    assert matched_by_theme["Nature 015"] == "Nature 015"


# ---------------------------------------------------------------------------
# 3. clients.py
# ---------------------------------------------------------------------------


def test_build_strict_json_schema() -> None:
    for schema_cls in (prompts.W0Output, prompts.W1Output):
        schema = clients.build_strict_json_schema(schema_cls)
        assert schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"].keys())


def test_openrouter_fallback_and_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    img_path = tmp_path / "sample.jpg"
    _write_dummy_jpeg(img_path)

    class FakeCompletions:
        def __init__(self, responses: list[object]) -> None:
            self._responses = responses
            self.calls: list[dict] = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            nxt = self._responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    # 1) 400 unsupported json_schema -> fallback to json_object
    bad_req = openai.BadRequestError(
        message="json_schema response_format is not supported for this model",
        response=SimpleNamespace(
            status_code=400,
            headers={},
            history=[],
            next_request=None,
            request=SimpleNamespace(headers={}),
        ),
        body=None,
    )
    ok_resp = SimpleNamespace(
        model="mock-openrouter-model",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "visual_cue": "Bright flowers.",
                            "valence": 7,
                            "valence_insufficient": False,
                            "arousal": 4,
                            "arousal_insufficient": False,
                        }
                    ),
                    refusal=None,
                ),
            )
        ],
    )
    fake_completions = FakeCompletions([bad_req, ok_resp])
    monkeypatch.setattr(
        clients.openai,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=fake_completions)),
    )

    res = clients.call_openrouter(
        model_id="mock-openrouter-model",
        system_prompt=prompts.SYSTEM_PROMPT,
        user_prompt=prompts.W0_USER_PROMPT,
        image_path=img_path,
        schema_cls=prompts.W0Output,
        temperature=0.3,
        top_p=0.95,
        api_key="test-key",
    )
    assert res["status"] == "ok"
    assert res["schema_fallback_used"] is True
    assert len(fake_completions.calls) == 2
    assert fake_completions.calls[0]["response_format"]["type"] == "json_schema"
    assert fake_completions.calls[1]["response_format"] == {"type": "json_object"}

    # 2) Refusal detection (no retries)
    refusal_resp = SimpleNamespace(
        model="mock-openrouter-model",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=0),
        choices=[
            SimpleNamespace(
                finish_reason="content_filter",
                message=SimpleNamespace(content=None, refusal="Blocked by safety policy"),
            )
        ],
    )
    fake_completions_2 = FakeCompletions([refusal_resp])
    monkeypatch.setattr(
        clients.openai,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=fake_completions_2)),
    )
    res_refusal = clients.call_openrouter(
        model_id="mock-openrouter-model",
        system_prompt=prompts.SYSTEM_PROMPT,
        user_prompt=prompts.W0_USER_PROMPT,
        image_path=img_path,
        schema_cls=prompts.W0Output,
        temperature=0.3,
        top_p=0.95,
        api_key="test-key",
    )
    assert res_refusal["status"] == "api_refusal"
    assert len(fake_completions_2.calls) == 1


def test_google_refusal_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    img_path = tmp_path / "sample.jpg"
    _write_dummy_jpeg(img_path)

    fake_resp = SimpleNamespace(
        model_version="mock-gemini-v1",
        usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=0),
        prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
        candidates=[],
        text=None,
    )
    monkeypatch.setattr(
        clients.genai,
        "Client",
        lambda **kwargs: SimpleNamespace(
            models=SimpleNamespace(generate_content=lambda **kw: fake_resp)
        ),
    )

    res = clients.call_google(
        model_id="mock-gemini-model",
        system_prompt=prompts.SYSTEM_PROMPT,
        user_prompt=prompts.W0_USER_PROMPT,
        image_path=img_path,
        schema_cls=prompts.W0Output,
        temperature=0.3,
        top_p=0.95,
        api_key="test-key",
    )
    assert res["status"] == "api_refusal"
    assert "SAFETY" in (res["error_message"] or "")


# ---------------------------------------------------------------------------
# 4. collect.py & 5. inspect_runs.py
# ---------------------------------------------------------------------------


def test_collect_dry_run_limit_resume_and_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    oasis_csv, images_dir = _create_synthetic_oasis(tmp_path, count=100)
    manifests_dir = tmp_path / "manifests"
    sample_oasis.main(
        [
            "--mode",
            "pilot50",
            "--oasis-csv",
            str(oasis_csv),
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(manifests_dir),
        ]
    )
    manifest_path = manifests_dir / "manifest_pilot50.csv"
    out_jsonl = tmp_path / "runs" / "pilot_mock.jsonl"

    called = 0

    def fail_if_called(**kwargs):
        nonlocal called
        called += 1
        raise AssertionError("API should not be called during --dry-run")

    monkeypatch.setitem(collect.PROVIDER_CLIENTS, "google", fail_if_called)

    # Dry run: 3 images * 2 conditions * 2 replications = 12 planned calls, 0 executed.
    dry_args = collect.parse_args(
        [
            "--provider",
            "google",
            "--model",
            "mock-vlm",
            "--manifest",
            str(manifest_path),
            "--images-dir",
            str(images_dir),
            "--conditions",
            "W0,W1",
            "--replications",
            "2",
            "--researcher",
            "TestResearcher",
            "--out",
            str(out_jsonl),
            "--limit",
            "3",
            "--sleep",
            "0",
            "--dry-run",
        ]
    )
    dry_summary = collect.run_collection(dry_args)
    assert dry_summary == {"total_planned": 12, "skipped": 0, "remaining": 12, "executed": 0}
    assert called == 0
    assert not out_jsonl.exists()
    dry_stdout = capsys.readouterr().out
    assert "Remaining calls: 12" in dry_stdout

    # Run with mocked client producing ok, schema_error, and api_refusal.
    call_counter = 0

    def mock_client(**kwargs):
        nonlocal call_counter
        call_counter += 1
        schema_cls = kwargs["schema_cls"]
        if call_counter == 1:
            return {
                "raw_text": "{not valid json",
                "model_version_returned": "mock-v1",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "latency_ms": 12.5,
                "status": "ok",
                "error_message": None,
                "schema_fallback_used": False,
            }
        if call_counter == 2:
            return {
                "raw_text": None,
                "model_version_returned": "mock-v1",
                "prompt_tokens": 10,
                "completion_tokens": 0,
                "latency_ms": 8.0,
                "status": "api_refusal",
                "error_message": "Safety block",
                "schema_fallback_used": False,
            }
        if schema_cls is prompts.W0Output:
            payload = {
                "visual_cue": "Green trees.",
                "valence": 7,
                "valence_insufficient": False,
                "arousal": 3,
                "arousal_insufficient": False,
            }
        else:
            payload = {
                "cue_color_lighting": "Bright daylight.",
                "cue_composition_texture": "Wide landscape.",
                "cue_subject_context": "Trees on a hill.",
                "visual_cue": "Sunlit green hill.",
                "valence": None,
                "valence_insufficient": True,
                "arousal": 4,
                "arousal_insufficient": False,
            }
        return {
            "raw_text": json.dumps(payload),
            "model_version_returned": "mock-v1",
            "prompt_tokens": 20,
            "completion_tokens": 15,
            "latency_ms": 25.0,
            "status": "ok",
            "error_message": None,
            "schema_fallback_used": False,
        }

    monkeypatch.setitem(collect.PROVIDER_CLIENTS, "google", mock_client)
    run_args = collect.parse_args(
        [
            "--provider",
            "google",
            "--model",
            "mock-vlm",
            "--manifest",
            str(manifest_path),
            "--images-dir",
            str(images_dir),
            "--conditions",
            "W0,W1",
            "--replications",
            "2",
            "--researcher",
            "TestResearcher",
            "--out",
            str(out_jsonl),
            "--limit",
            "3",
            "--sleep",
            "0",
        ]
    )
    first_summary = collect.run_collection(run_args)
    assert first_summary == {"total_planned": 12, "skipped": 0, "remaining": 12, "executed": 12}

    # Resume should skip the 10 'ok' calls and re-run only the 2 non-ok calls (schema_error + api_refusal).
    resume_args = collect.parse_args(
        [
            "--provider",
            "google",
            "--model",
            "mock-vlm",
            "--manifest",
            str(manifest_path),
            "--images-dir",
            str(images_dir),
            "--conditions",
            "W0,W1",
            "--replications",
            "2",
            "--researcher",
            "TestResearcher",
            "--out",
            str(out_jsonl),
            "--limit",
            "3",
            "--sleep",
            "0",
            "--resume",
        ]
    )
    resume_summary = collect.run_collection(resume_args)
    assert resume_summary == {"total_planned": 12, "skipped": 10, "remaining": 2, "executed": 2}

    # --only-replications 4 should plan only replication 4 (3 images * 2 conditions = 6 calls).
    rep4_args = collect.parse_args(
        [
            "--provider",
            "google",
            "--model",
            "mock-vlm",
            "--manifest",
            str(manifest_path),
            "--images-dir",
            str(images_dir),
            "--conditions",
            "W0,W1",
            "--only-replications",
            "4",
            "--researcher",
            "TestResearcher",
            "--out",
            str(out_jsonl),
            "--limit",
            "3",
            "--sleep",
            "0",
            "--dry-run",
        ]
    )
    rep4_summary = collect.run_collection(rep4_args)
    assert rep4_summary["total_planned"] == 6

    # inspect_runs.py should summarize all 14 logged records and export all 14 rows to CSV.
    export_csv = tmp_path / "runs" / "combined_clean.csv"
    inspect_runs.main(["--runs-dir", str(tmp_path / "runs"), "--export-csv", str(export_csv)])
    with export_csv.open("r", encoding="utf-8", newline="") as handle:
        exported_rows = list(csv.DictReader(handle))
    assert len(exported_rows) == 14
    statuses = [r["status"] for r in exported_rows]
    assert "schema_error" in statuses
    assert "api_refusal" in statuses
    assert statuses.count("ok") == 12
