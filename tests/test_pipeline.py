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


def test_schemas_preserve_exact_field_order() -> None:
    expected_w0 = [
        "valence_insufficient",
        "valence",
        "arousal_insufficient",
        "arousal",
        "visual_cue",
    ]
    expected_w1 = [
        "cue_color_lighting",
        "cue_composition_texture",
        "cue_subject_context",
        "visual_cue",
        "valence_insufficient",
        "valence",
        "arousal_insufficient",
        "arousal",
    ]
    assert list(prompts.W0Output.model_fields.keys()) == expected_w0
    assert list(prompts.W1Output.model_fields.keys()) == expected_w1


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
    assert all(r["sampling_mode"] == "custom" for r in exported_rows)


def test_google_response_json_schema_and_omits_temp_when_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "sample.jpg"
    _write_dummy_jpeg(img_path)

    captured_configs: list[object] = []

    def fake_generate_content(**kwargs):
        captured_configs.append(kwargs["config"])
        return SimpleNamespace(
            model_version="gemini-3.5-flash-lite",
            usage_metadata=SimpleNamespace(prompt_token_count=15, candidates_token_count=25),
            prompt_feedback=None,
            candidates=[SimpleNamespace(finish_reason="STOP")],
            text=json.dumps(
                {
                    "visual_cue": "A calm lake.",
                    "valence": 7,
                    "valence_insufficient": False,
                    "arousal": 3,
                    "arousal_insufficient": False,
                }
            ),
        )

    monkeypatch.setattr(
        clients.genai,
        "Client",
        lambda **kwargs: SimpleNamespace(
            models=SimpleNamespace(generate_content=fake_generate_content)
        ),
    )

    res = clients.call_google(
        model_id="gemini-3.5-flash-lite",
        system_prompt=prompts.SYSTEM_PROMPT,
        user_prompt=prompts.W0_USER_PROMPT,
        image_path=img_path,
        schema_cls=prompts.W0Output,
        temperature=None,
        top_p=None,
        api_key="test-key",
    )
    assert res["status"] == "ok"
    assert len(captured_configs) == 1
    cfg = captured_configs[0]
    assert cfg.response_schema is None
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema["additionalProperties"] is False
    assert cfg.response_json_schema["required"] == list(prompts.W0Output.model_fields.keys())
    assert cfg.temperature is None
    assert cfg.top_p is None


def test_openrouter_provider_pinning_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "sample.jpg"
    _write_dummy_jpeg(img_path)

    calls: list[dict] = []

    def make_ok_response(provider_attr=None, model_extra=None):
        return SimpleNamespace(
            model="qwen/qwen-vl-mock",
            provider=provider_attr,
            model_extra=model_extra,
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=22),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "visual_cue": "Mountain ridge.",
                                "valence": 6,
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

    responses = [
        make_ok_response(provider_attr="deepinfra"),
        make_ok_response(provider_attr=None, model_extra={"provider": "alibaba"}),
    ]

    def fake_create(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(
        clients.openai,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        ),
    )

    res_auto = clients.call_openrouter(
        model_id="qwen/qwen-vl-mock",
        system_prompt=prompts.SYSTEM_PROMPT,
        user_prompt=prompts.W0_USER_PROMPT,
        image_path=img_path,
        schema_cls=prompts.W0Output,
        temperature=0.3,
        top_p=0.95,
        provider_order=None,
        api_key="test-key",
    )
    assert res_auto["status"] == "ok"
    assert res_auto["openrouter_provider_returned"] == "deepinfra"
    assert calls[0]["extra_body"] == {"provider": {"require_parameters": True}}

    res_pinned = clients.call_openrouter(
        model_id="qwen/qwen-vl-mock",
        system_prompt=prompts.SYSTEM_PROMPT,
        user_prompt=prompts.W0_USER_PROMPT,
        image_path=img_path,
        schema_cls=prompts.W0Output,
        temperature=0.3,
        top_p=0.95,
        provider_order=["alibaba"],
        api_key="test-key",
    )
    assert res_pinned["status"] == "ok"
    assert res_pinned["openrouter_provider_returned"] == "alibaba"
    assert calls[1]["extra_body"] == {
        "provider": {
            "order": ["alibaba"],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
    }


def test_collect_server_default_sampling_and_openrouter_provenance(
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

    google_calls: list[dict] = []

    def mock_google(**kwargs):
        google_calls.append(kwargs)
        return {
            "raw_text": json.dumps(
                {
                    "visual_cue": "Bright sky.",
                    "valence": 7,
                    "valence_insufficient": False,
                    "arousal": 4,
                    "arousal_insufficient": False,
                }
            ),
            "model_version_returned": "gemini-3.5-flash-lite",
            "prompt_tokens": 10,
            "completion_tokens": 12,
            "latency_ms": 15.0,
            "status": "ok",
            "error_message": None,
            "schema_fallback_used": False,
            "openrouter_provider_returned": None,
        }

    monkeypatch.setitem(collect.PROVIDER_CLIENTS, "google", mock_google)
    google_jsonl = tmp_path / "runs" / "google_default.jsonl"
    google_args = collect.parse_args(
        [
            "--provider",
            "google",
            "--model",
            "gemini-3.5-flash-lite",
            "--manifest",
            str(manifest_path),
            "--images-dir",
            str(images_dir),
            "--conditions",
            "W0",
            "--replications",
            "1",
            "--researcher",
            "TestResearcher",
            "--out",
            str(google_jsonl),
            "--limit",
            "1",
            "--sleep",
            "0",
        ]
    )
    collect.run_collection(google_args)
    out_text = capsys.readouterr().out
    assert "server-default sampling" in out_text
    assert google_calls[0]["temperature"] is None
    assert google_calls[0]["top_p"] is None

    google_rec = json.loads(google_jsonl.read_text(encoding="utf-8").strip())
    assert google_rec["sampling_mode"] == "server_default"
    assert google_rec["temperature"] is None
    assert google_rec["top_p"] is None

    # OpenRouter run with --openrouter-provider alibaba and --temp none
    or_calls: list[dict] = []

    def mock_openrouter(**kwargs):
        or_calls.append(kwargs)
        return {
            "raw_text": json.dumps(
                {
                    "visual_cue": "Ocean waves.",
                    "valence": 6,
                    "valence_insufficient": False,
                    "arousal": 5,
                    "arousal_insufficient": False,
                }
            ),
            "model_version_returned": "qwen/qwen-vl-mock",
            "prompt_tokens": 14,
            "completion_tokens": 16,
            "latency_ms": 30.0,
            "status": "ok",
            "error_message": None,
            "schema_fallback_used": False,
            "openrouter_provider_returned": "alibaba",
        }

    monkeypatch.setitem(collect.PROVIDER_CLIENTS, "openrouter", mock_openrouter)
    or_jsonl = tmp_path / "runs" / "openrouter_pinned.jsonl"
    or_args = collect.parse_args(
        [
            "--provider",
            "openrouter",
            "--model",
            "qwen/qwen-vl-mock",
            "--manifest",
            str(manifest_path),
            "--images-dir",
            str(images_dir),
            "--conditions",
            "W0",
            "--replications",
            "1",
            "--researcher",
            "TestResearcher",
            "--out",
            str(or_jsonl),
            "--temp",
            "none",
            "--top-p",
            "none",
            "--openrouter-provider",
            "alibaba",
            "--limit",
            "1",
            "--sleep",
            "0",
        ]
    )
    collect.run_collection(or_args)
    assert or_calls[0]["provider_order"] == ["alibaba"]
    assert or_calls[0]["temperature"] is None
    assert or_calls[0]["top_p"] is None

    or_rec = json.loads(or_jsonl.read_text(encoding="utf-8").strip())
    assert or_rec["sampling_mode"] == "server_default"
    assert or_rec["openrouter_provider_requested"] == "alibaba"
    assert or_rec["openrouter_provider_returned"] == "alibaba"

    export_csv = tmp_path / "runs" / "combined_clean.csv"
    inspect_runs.main(["--runs-dir", str(tmp_path / "runs"), "--export-csv", str(export_csv)])
    summary_out = capsys.readouterr().out
    assert "or_provider" in summary_out
    assert "alibaba" in summary_out

    with export_csv.open("r", encoding="utf-8", newline="") as handle:
        exported = list(csv.DictReader(handle))
    assert len(exported) == 2
    by_provider = {r["provider"]: r for r in exported}
    assert by_provider["google"]["sampling_mode"] == "server_default"
    assert by_provider["openrouter"]["openrouter_provider_requested"] == "alibaba"
    assert by_provider["openrouter"]["openrouter_provider_returned"] == "alibaba"


def test_openrouter_raw_jpeg_passthrough_and_png_fallback(tmp_path: Path) -> None:
    import base64

    rgb_jpg = tmp_path / "rgb.jpg"
    Image.new("RGB", (12, 12), color=(40, 80, 120)).save(rgb_jpg, format="JPEG", quality=92)
    rgb_uri = clients._encode_image_data_uri(rgb_jpg)
    assert rgb_uri.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(rgb_uri.split(",", 1)[1]) == rgb_jpg.read_bytes()

    gray_jpg = tmp_path / "gray.jpeg"
    Image.new("L", (12, 12), color=128).save(gray_jpg, format="JPEG", quality=90)
    gray_uri = clients._encode_image_data_uri(gray_jpg)
    assert gray_uri.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(gray_uri.split(",", 1)[1]) == gray_jpg.read_bytes()

    png_path = tmp_path / "fallback.png"
    Image.new("RGBA", (12, 12), color=(10, 20, 30, 255)).save(png_path, format="PNG")
    png_uri = clients._encode_image_data_uri(png_path)
    assert png_uri.startswith("data:image/jpeg;base64,")
    decoded = base64.b64decode(png_uri.split(",", 1)[1])
    assert decoded[:2] == b"\xff\xd8"


def test_thinking_tokens_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "sample.jpg"
    _write_dummy_jpeg(img_path)

    # Google thoughts_token_count
    fake_google_resp = SimpleNamespace(
        model_version="gemini-3.5-flash-lite",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=20,
            thoughts_token_count=128,
        ),
        prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason="STOP")],
        text=json.dumps(
            {
                "valence_insufficient": False,
                "valence": 7,
                "arousal_insufficient": False,
                "arousal": 4,
                "visual_cue": "Sunlit garden.",
            }
        ),
    )
    monkeypatch.setattr(
        clients.genai,
        "Client",
        lambda **kwargs: SimpleNamespace(
            models=SimpleNamespace(generate_content=lambda **kw: fake_google_resp)
        ),
    )
    g_res = clients.call_google(
        model_id="gemini-3.5-flash-lite",
        system_prompt=prompts.SYSTEM_PROMPT,
        user_prompt=prompts.W0_USER_PROMPT,
        image_path=img_path,
        schema_cls=prompts.W0Output,
        api_key="test-key",
    )
    assert g_res["thinking_tokens"] == 128

    # OpenRouter completion_tokens_details.reasoning_tokens
    fake_or_resp = SimpleNamespace(
        model="qwen/qwen-vl-mock",
        provider="alibaba",
        usage=SimpleNamespace(
            prompt_tokens=15,
            completion_tokens=25,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=64),
        ),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "valence_insufficient": False,
                            "valence": 6,
                            "arousal_insufficient": False,
                            "arousal": 3,
                            "visual_cue": "Quiet street.",
                        }
                    ),
                    refusal=None,
                ),
            )
        ],
    )
    monkeypatch.setattr(
        clients.openai,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kw: fake_or_resp)
            )
        ),
    )
    or_res = clients.call_openrouter(
        model_id="qwen/qwen-vl-mock",
        system_prompt=prompts.SYSTEM_PROMPT,
        user_prompt=prompts.W0_USER_PROMPT,
        image_path=img_path,
        schema_cls=prompts.W0Output,
        temperature=0.3,
        top_p=0.95,
        api_key="test-key",
    )
    assert or_res["thinking_tokens"] == 64


def test_resume_prompt_hash_mismatch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    out_jsonl = tmp_path / "runs" / "mismatch.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text(
        json.dumps(
            {
                "model_id": "mock-vlm",
                "condition": "W0",
                "prompt_sha256": "stale_hash_0000",
                "replication_idx": 1,
                "image_id": "I001",
                "status": "ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setitem(
        collect.PROVIDER_CLIENTS,
        "google",
        lambda **kw: (_ for _ in ()).throw(AssertionError("Should not call API on mismatch")),
    )

    with pytest.raises(collect.PromptHashMismatchError, match="Prompt version mismatch"):
        args = collect.parse_args(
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
                "W0",
                "--replications",
                "1",
                "--researcher",
                "TestResearcher",
                "--out",
                str(out_jsonl),
                "--limit",
                "1",
                "--resume",
            ]
        )
        collect.run_collection(args)

    with pytest.raises(SystemExit) as exc_info:
        collect.main(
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
                "W0",
                "--replications",
                "1",
                "--researcher",
                "TestResearcher",
                "--out",
                str(out_jsonl),
                "--limit",
                "1",
                "--resume",
            ]
        )
    assert exc_info.value.code == 1


def test_inspect_runs_json_key_order_audit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = runs_dir / "order_audit.jsonl"

    w0_ordered = json.dumps(
        {
            "valence_insufficient": False,
            "valence": 7,
            "arousal_insufficient": False,
            "arousal": 4,
            "visual_cue": "Bright meadow.",
        }
    )
    w0_reordered = json.dumps(
        {
            "visual_cue": "Bright meadow.",
            "valence": 7,
            "valence_insufficient": False,
            "arousal": 4,
            "arousal_insufficient": False,
        }
    )

    records = [
        {
            "provider": "google",
            "model_id": "mock-vlm",
            "condition": "W0",
            "researcher_name": "Tester",
            "status": "ok",
            "raw_response_text": w0_ordered,
            "parsed_output": json.loads(w0_ordered),
            "thinking_tokens": 42,
            "prompt_tokens": 10,
            "completion_tokens": 15,
            "latency_ms": 20.0,
        },
        {
            "provider": "google",
            "model_id": "mock-vlm",
            "condition": "W0",
            "researcher_name": "Tester",
            "status": "ok",
            "raw_response_text": w0_reordered,
            "parsed_output": json.loads(w0_reordered),
            "thinking_tokens": 0,
            "prompt_tokens": 10,
            "completion_tokens": 15,
            "latency_ms": 22.0,
        },
        {
            "provider": "google",
            "model_id": "mock-vlm",
            "condition": "W0",
            "researcher_name": "Tester",
            "status": "api_refusal",
            "raw_response_text": None,
            "parsed_output": None,
            "thinking_tokens": None,
            "prompt_tokens": 10,
            "completion_tokens": 0,
            "latency_ms": 10.0,
        },
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )

    export_csv = runs_dir / "combined_clean.csv"
    inspect_runs.main(["--runs-dir", str(runs_dir), "--export-csv", str(export_csv)])
    summary_out = capsys.readouterr().out
    assert "ord_err" in summary_out
    summaries = inspect_runs.summarize_records(inspect_runs.load_run_records(runs_dir))
    assert summaries[0]["ord_err"] == 1

    with export_csv.open("r", encoding="utf-8", newline="") as handle:
        exported = list(csv.DictReader(handle))
    assert [r["order_ok"] for r in exported] == ["True", "False", ""]
    assert [r["thinking_tokens"] for r in exported] == ["42", "0", ""]


def test_openrouter_reasoning_effort_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    img_path = tmp_path / "sample.jpg"
    _write_dummy_jpeg(img_path)

    captured_calls: list[dict] = []

    def fake_create(**kwargs):
        captured_calls.append(kwargs)
        return SimpleNamespace(
            model="qwen/qwen-vl-mock",
            provider="alibaba",
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=20,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
            ),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "valence_insufficient": False,
                                "valence": 6,
                                "arousal_insufficient": False,
                                "arousal": 3,
                                "visual_cue": "Quiet forest.",
                            }
                        ),
                        refusal=None,
                    ),
                )
            ],
        )

    monkeypatch.setattr(
        clients.openai,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        ),
    )

    clients.call_openrouter(
        model_id="qwen/qwen-vl-mock",
        system_prompt=prompts.SYSTEM_PROMPT,
        user_prompt=prompts.W0_USER_PROMPT,
        image_path=img_path,
        schema_cls=prompts.W0Output,
        temperature=0.3,
        top_p=0.95,
        provider_order=["alibaba"],
        reasoning_effort="none",
        api_key="test-key",
    )
    assert captured_calls[0]["extra_body"] == {
        "provider": {
            "order": ["alibaba"],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
        "reasoning": {"effort": "none"},
    }

    # End-to-end collect.py -> JSONL -> inspect_runs.py CSV & think_tok summary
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
    out_jsonl = tmp_path / "runs" / "or_reasoning.jsonl"

    dry_args = collect.parse_args(
        [
            "--provider",
            "openrouter",
            "--model",
            "qwen/qwen-vl-mock",
            "--manifest",
            str(manifest_path),
            "--images-dir",
            str(images_dir),
            "--conditions",
            "W0",
            "--replications",
            "1",
            "--researcher",
            "TestResearcher",
            "--out",
            str(out_jsonl),
            "--openrouter-provider",
            "alibaba",
            "--openrouter-reasoning-effort",
            "none",
            "--limit",
            "1",
            "--sleep",
            "0",
            "--dry-run",
        ]
    )
    collect.run_collection(dry_args)
    dry_out = capsys.readouterr().out
    assert "Reasoning eff:   none" in dry_out

    or_calls: list[dict] = []

    def mock_openrouter(**kwargs):
        or_calls.append(kwargs)
        return {
            "raw_text": json.dumps(
                {
                    "valence_insufficient": False,
                    "valence": 6,
                    "arousal_insufficient": False,
                    "arousal": 3,
                    "visual_cue": "Quiet forest.",
                }
            ),
            "model_version_returned": "qwen/qwen-vl-mock",
            "prompt_tokens": 12,
            "completion_tokens": 18,
            "thinking_tokens": 55,
            "latency_ms": 20.0,
            "status": "ok",
            "error_message": None,
            "schema_fallback_used": False,
            "openrouter_provider_returned": "alibaba",
        }

    monkeypatch.setitem(collect.PROVIDER_CLIENTS, "openrouter", mock_openrouter)
    run_args = collect.parse_args(
        [
            "--provider",
            "openrouter",
            "--model",
            "qwen/qwen-vl-mock",
            "--manifest",
            str(manifest_path),
            "--images-dir",
            str(images_dir),
            "--conditions",
            "W0",
            "--replications",
            "1",
            "--researcher",
            "TestResearcher",
            "--out",
            str(out_jsonl),
            "--openrouter-provider",
            "alibaba",
            "--openrouter-reasoning-effort",
            "none",
            "--limit",
            "1",
            "--sleep",
            "0",
        ]
    )
    collect.run_collection(run_args)
    assert or_calls[0]["reasoning_effort"] == "none"

    rec = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert rec["reasoning_effort_requested"] == "none"

    export_csv = tmp_path / "runs" / "combined_clean.csv"
    inspect_runs.main(["--runs-dir", str(tmp_path / "runs"), "--export-csv", str(export_csv)])
    summary_out = capsys.readouterr().out
    assert "think_tok" in summary_out
    assert "55" in summary_out

    with export_csv.open("r", encoding="utf-8", newline="") as handle:
        exported_rows = list(csv.DictReader(handle))
    assert len(exported_rows) == 1
    assert exported_rows[0]["reasoning_effort_requested"] == "none"
