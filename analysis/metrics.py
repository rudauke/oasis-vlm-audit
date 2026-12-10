"""Reusable cyberpsychometric metrics for OASIS VLM audit logs."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from inspect_runs import PARSED_OUTPUT_COLUMNS, check_json_key_order

OASIS_MIN = 1.0
OASIS_RANGE = 6.0
VLM_MIN = 1.0
VLM_RANGE = 9.0


# ---------------------------------------------------------------------------
# Scale Normalization Helpers
# ---------------------------------------------------------------------------


def normalize_oasis(values: Any) -> Any:
    """Normalize OASIS 1-7 ratings linearly to [0, 1]."""
    return (values - OASIS_MIN) / OASIS_RANGE


def normalize_vlm(values: Any) -> Any:
    """Normalize VLM 1-10 ratings linearly to [0, 1]."""
    return (values - VLM_MIN) / VLM_RANGE


def vlm_to_oasis_scale(values: Any) -> Any:
    """Project VLM 1-10 ratings linearly onto the OASIS 1-7 scale."""
    return OASIS_MIN + normalize_vlm(values) * OASIS_RANGE


# ---------------------------------------------------------------------------
# Numerical Guards & Classification Helpers
# ---------------------------------------------------------------------------


def safe_pearsonr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Return Pearson r, or NaN if <2 pairs or either array has zero variance."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    mask = np.isfinite(ax) & np.isfinite(ay)
    ax, ay = ax[mask], ay[mask]
    if ax.size < 2 or np.std(ax) == 0.0 or np.std(ay) == 0.0:
        return float("nan")
    return float(stats.pearsonr(ax, ay).statistic)


def safe_spearmanr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Return Spearman rho, or NaN if <2 pairs or either array has zero variance."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    mask = np.isfinite(ax) & np.isfinite(ay)
    ax, ay = ax[mask], ay[mask]
    if ax.size < 2 or np.std(ax) == 0.0 or np.std(ay) == 0.0:
        return float("nan")
    return float(stats.spearmanr(ax, ay).statistic)


def lins_ccc(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Compute Lin's Concordance Correlation Coefficient, guarded for zero variance."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    mask = np.isfinite(ax) & np.isfinite(ay)
    ax, ay = ax[mask], ay[mask]
    if ax.size < 2:
        return float("nan")
    vx = float(np.var(ax))
    vy = float(np.var(ay))
    if vx == 0.0 or vy == 0.0:
        return float("nan")
    mean_diff = float(np.mean(ax) - np.mean(ay))
    cov = float(np.mean((ax - np.mean(ax)) * (ay - np.mean(ay))))
    denom = vx + vy + mean_diff * mean_diff
    if denom == 0.0:
        return float("nan")
    return float((2.0 * cov) / denom)


def safe_wilcoxon(diffs: Sequence[float] | np.ndarray) -> float:
    """Return Wilcoxon signed-rank p-value, returning 1.0 when all diffs are zero."""
    arr = np.asarray(diffs, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if np.all(arr == 0.0):
        return 1.0
    return float(stats.wilcoxon(arr).pvalue)


def bootstrap_ci(
    fn: Callable[..., float],
    *arrays: Sequence[float] | np.ndarray,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap CI across aligned 1D arrays."""
    converted = [np.asarray(a, dtype=float) for a in arrays]
    n = converted[0].size
    if n < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sampled = [arr[idx] for arr in converted]
        boot_vals[b] = fn(*sampled)
    valid = boot_vals[np.isfinite(boot_vals)]
    if valid.size == 0:
        return float("nan"), float("nan")
    alpha = (1.0 - ci) / 2.0
    return (
        float(np.quantile(valid, alpha)),
        float(np.quantile(valid, 1.0 - alpha)),
    )


def koo_li_class(icc: float) -> str:
    """Koo & Li (2016) ICC reliability interpretation label."""
    if not np.isfinite(icc):
        return "N/A"
    if icc >= 0.90:
        return "Excellent"
    if icc >= 0.75:
        return "Good"
    if icc >= 0.50:
        return "Moderate"
    return "Poor"


def nmae_class(nmae: float) -> str:
    """Normalized MAE agreement threshold label."""
    if not np.isfinite(nmae):
        return "N/A"
    if nmae <= 0.05:
        return "Near-ideal"
    if nmae <= 0.10:
        return "Moderate"
    if nmae <= 0.20:
        return "Low"
    return "Non-acceptable"


def spearman_brown_runs_for_target(icc31: float, target: float = 0.90) -> int | None:
    """Minimum replications k required for ICC(3,k) >= target via Spearman-Brown."""
    if not np.isfinite(icc31) or icc31 <= 0.0:
        return None
    if icc31 >= target:
        return 1
    required = (target / (1.0 - target)) * ((1.0 - icc31) / icc31)
    return int(math.ceil(round(required, 12)))


# ---------------------------------------------------------------------------
# Data Loading & Deduplication
# ---------------------------------------------------------------------------


def _resolve_jsonl_paths(paths_or_dir: Path | str | Sequence[Path | str]) -> list[Path]:
    if isinstance(paths_or_dir, (Path, str)):
        p = Path(paths_or_dir)
        if p.is_dir():
            return sorted(p.glob("*.jsonl"))
        if p.is_file():
            return [p]
        raise FileNotFoundError(f"Path not found: {p}")
    resolved = [Path(item) for item in paths_or_dir]
    for p in resolved:
        if not p.is_file():
            raise FileNotFoundError(f"JSONL file not found: {p}")
    return resolved


def load_runs(paths_or_dir: Path | str | Sequence[Path | str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load JSONL run logs into (df_raw, df_clean) with normalized scales & deduplication."""
    paths = _resolve_jsonl_paths(paths_or_dir)
    rows: list[dict[str, Any]] = []

    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_num, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path} line {line_num}: {exc}") from exc

                parsed = rec.get("parsed_output") if isinstance(rec.get("parsed_output"), dict) else {}
                flat: dict[str, Any] = {
                    "source_file": path.name,
                    "run_batch_id": rec.get("run_batch_id"),
                    "researcher_name": rec.get("researcher_name"),
                    "timestamp_utc": rec.get("timestamp_utc"),
                    "calendar_date": rec.get("calendar_date"),
                    "provider": rec.get("provider"),
                    "model_id": rec.get("model_id"),
                    "model_version_returned": rec.get("model_version_returned"),
                    "condition": rec.get("condition"),
                    "prompt_sha256": rec.get("prompt_sha256"),
                    "replication_idx": rec.get("replication_idx"),
                    "presentation_order_idx": rec.get("presentation_order_idx"),
                    "random_seed": rec.get("random_seed"),
                    "sampling_mode": rec.get("sampling_mode"),
                    "temperature": rec.get("temperature"),
                    "top_p": rec.get("top_p"),
                    "openrouter_provider_requested": rec.get("openrouter_provider_requested"),
                    "openrouter_provider_returned": rec.get("openrouter_provider_returned"),
                    "reasoning_effort_requested": rec.get("reasoning_effort_requested"),
                    "image_id": rec.get("image_id"),
                    "filename": rec.get("filename"),
                    "stratum": rec.get("stratum"),
                    "is_ambiguous": rec.get("is_ambiguous"),
                    "oasis_valence_mean": rec.get("oasis_valence_mean"),
                    "oasis_valence_sd": rec.get("oasis_valence_sd"),
                    "oasis_arousal_mean": rec.get("oasis_arousal_mean"),
                    "oasis_arousal_sd": rec.get("oasis_arousal_sd"),
                    "status": rec.get("status"),
                    "error_message": rec.get("error_message"),
                    "raw_response_text": rec.get("raw_response_text"),
                    "latency_ms": rec.get("latency_ms"),
                    "prompt_tokens": rec.get("prompt_tokens"),
                    "completion_tokens": rec.get("completion_tokens"),
                    "thinking_tokens": rec.get("thinking_tokens"),
                    "schema_fallback_used": rec.get("schema_fallback_used", False),
                    "order_ok": check_json_key_order(rec),
                }
                for col in PARSED_OUTPUT_COLUMNS:
                    flat[col] = parsed.get(col)
                rows.append(flat)

    if not rows:
        empty = pd.DataFrame()
        return empty, empty.copy()

    df_raw = pd.DataFrame(rows)
    for num_col in (
        "oasis_valence_mean",
        "oasis_valence_sd",
        "oasis_arousal_mean",
        "oasis_arousal_sd",
        "valence",
        "arousal",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "thinking_tokens",
    ):
        df_raw[num_col] = pd.to_numeric(df_raw[num_col], errors="coerce")

    df_raw["norm_oasis_valence"] = normalize_oasis(df_raw["oasis_valence_mean"])
    df_raw["norm_oasis_arousal"] = normalize_oasis(df_raw["oasis_arousal_mean"])
    df_raw["norm_vlm_valence"] = normalize_vlm(df_raw["valence"])
    df_raw["norm_vlm_arousal"] = normalize_vlm(df_raw["arousal"])
    df_raw["vlm_valence_on_oasis_scale"] = vlm_to_oasis_scale(df_raw["valence"])
    df_raw["vlm_arousal_on_oasis_scale"] = vlm_to_oasis_scale(df_raw["arousal"])

    df_clean = df_raw[df_raw["status"] == "ok"].copy()
    if not df_clean.empty:
        df_clean["_ts_sort"] = pd.to_datetime(df_clean["timestamp_utc"], utc=True, errors="coerce")
        df_clean["_or_prov_key"] = df_clean["openrouter_provider_returned"].fillna("__NONE__")
        df_clean = (
            df_clean.sort_values("_ts_sort", kind="mergesort")
            .drop_duplicates(
                subset=[
                    "provider",
                    "model_id",
                    "_or_prov_key",
                    "condition",
                    "prompt_sha256",
                    "replication_idx",
                    "image_id",
                ],
                keep="last",
            )
            .drop(columns=["_ts_sort", "_or_prov_key"])
            .reset_index(drop=True)
        )

    return df_raw, df_clean


# ---------------------------------------------------------------------------
# Audit Summary & Abstention
# ---------------------------------------------------------------------------


def compute_audit_summary(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Summarize call counts, errors, key-order mismatches, thinking tokens, and abstentions."""
    if df_raw.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    group_cols = ["model_id", "condition", "openrouter_provider_returned"]
    for (model_id, condition, or_prov), grp in df_raw.groupby(group_cols, dropna=False, sort=True):
        ok_grp = grp[grp["status"] == "ok"]
        n_ok = int(len(ok_grp))
        val_insuff = int((ok_grp["valence_insufficient"] == True).sum()) if n_ok else 0  # noqa: E712
        aro_insuff = int((ok_grp["arousal_insufficient"] == True).sum()) if n_ok else 0  # noqa: E712
        ord_err = int((ok_grp["order_ok"] == False).sum()) if n_ok else 0  # noqa: E712
        think_series = grp["thinking_tokens"].dropna()
        rows.append(
            {
                "model_id": model_id,
                "condition": condition,
                "openrouter_provider_returned": or_prov if pd.notna(or_prov) else None,
                "total_calls": int(len(grp)),
                "ok": n_ok,
                "schema_error": int((grp["status"] == "schema_error").sum()),
                "api_refusal": int((grp["status"] == "api_refusal").sum()),
                "api_error": int((grp["status"] == "api_error").sum()),
                "ord_err": ord_err,
                "mean_thinking_tokens": float(think_series.mean()) if not think_series.empty else float("nan"),
                "val_abstention_pct": (100.0 * val_insuff / n_ok) if n_ok else float("nan"),
                "aro_abstention_pct": (100.0 * aro_insuff / n_ok) if n_ok else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def compute_abstention_by_stratum(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Compute valence and arousal abstention rates (%) per model, condition, and stratum."""
    if df_clean.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (model_id, condition, stratum), grp in df_clean.groupby(
        ["model_id", "condition", "stratum"], dropna=False, sort=True
    ):
        n = int(len(grp))
        val_insuff = int((grp["valence_insufficient"] == True).sum())  # noqa: E712
        aro_insuff = int((grp["arousal_insufficient"] == True).sum())  # noqa: E712
        rows.append(
            {
                "model_id": model_id,
                "condition": condition,
                "stratum": stratum,
                "n_ok": n,
                "val_abstention_count": val_insuff,
                "val_abstention_pct": (100.0 * val_insuff / n) if n else float("nan"),
                "aro_abstention_count": aro_insuff,
                "aro_abstention_pct": (100.0 * aro_insuff / n) if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# ICC(2,1), ICC(2,k), ICC(3,1), ICC(3,k) with McGraw & Wong (1996) 95% CIs
# ---------------------------------------------------------------------------


def _nan_icc_result() -> dict[str, float]:
    return {
        "icc_2_1": float("nan"),
        "icc_2_1_ci_low": float("nan"),
        "icc_2_1_ci_high": float("nan"),
        "icc_2_k": float("nan"),
        "icc_2_k_ci_low": float("nan"),
        "icc_2_k_ci_high": float("nan"),
        "icc_3_1": float("nan"),
        "icc_3_1_ci_low": float("nan"),
        "icc_3_1_ci_high": float("nan"),
        "icc_3_k": float("nan"),
        "icc_3_k_ci_low": float("nan"),
        "icc_3_k_ci_high": float("nan"),
    }


def compute_icc_metrics(matrix: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Compute ICC(2,1), ICC(2,k), ICC(3,1), ICC(3,k) and McGraw & Wong (1996) CIs."""
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim != 2:
        return _nan_icc_result()
    mat = mat[~np.isnan(mat).any(axis=1)]
    n, k = mat.shape
    if n < 2 or k < 2:
        return _nan_icc_result()

    grand_mean = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)

    ss_r = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_c = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_t = float(np.sum((mat - grand_mean) ** 2))
    ss_e = max(0.0, ss_t - ss_r - ss_c)

    df_r = n - 1
    df_c = k - 1
    df_e = (n - 1) * (k - 1)

    ms_r = ss_r / df_r
    ms_c = ss_c / df_c
    ms_e = ss_e / df_e

    eps = 1e-12 * max(1.0, ms_r, ms_c)
    if ms_r <= 1e-15:
        return _nan_icc_result()

    if ms_e <= eps and ms_c <= eps:
        return {
            "icc_2_1": 1.0,
            "icc_2_1_ci_low": 1.0,
            "icc_2_1_ci_high": 1.0,
            "icc_2_k": 1.0,
            "icc_2_k_ci_low": 1.0,
            "icc_2_k_ci_high": 1.0,
            "icc_3_1": 1.0,
            "icc_3_1_ci_low": 1.0,
            "icc_3_1_ci_high": 1.0,
            "icc_3_k": 1.0,
            "icc_3_k_ci_low": 1.0,
            "icc_3_k_ci_high": 1.0,
        }

    ms_e_safe = max(ms_e, 1e-12 * ms_r)

    # Point estimates
    icc_3_1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e) if ms_e > eps else 1.0
    icc_3_k = (ms_r - ms_e) / ms_r if ms_e > eps else 1.0
    icc_2_1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e))
    icc_2_k = (ms_r - ms_e) / (ms_r + (ms_c - ms_e) / n)

    # ICC(3,1) and ICC(3,k) CIs (exact F distribution)
    if ms_e <= eps:
        icc31_lo, icc31_hi = 1.0, 1.0
        icc3k_lo, icc3k_hi = 1.0, 1.0
    else:
        f_obs = ms_r / ms_e_safe
        f_l = f_obs / float(stats.f.ppf(1.0 - alpha / 2.0, df_r, df_e))
        f_u = f_obs * float(stats.f.ppf(1.0 - alpha / 2.0, df_e, df_r))
        icc31_lo = float((f_l - 1.0) / (f_l + k - 1.0))
        icc31_hi = float((f_u - 1.0) / (f_u + k - 1.0))
        icc3k_lo = float(1.0 - 1.0 / f_l)
        icc3k_hi = float(1.0 - 1.0 / f_u)

    # ICC(2,1) Satterthwaite CI (McGraw & Wong, 1996)
    def _satterthwaite_ci_2_1(rho: float) -> tuple[float, float]:
        if rho >= 1.0 - 1e-12:
            if ms_c <= eps:
                return 1.0, 1.0
            rho_s = 1.0 - 1e-9
        else:
            rho_s = rho
        a = (k * rho_s) / (n * (1.0 - rho_s))
        b = 1.0 + (k * rho_s * (n - 1.0)) / (n * (1.0 - rho_s))
        denom_v = ((a * ms_c) ** 2) / df_c + ((b * ms_e_safe) ** 2) / df_e
        v = ((a * ms_c + b * ms_e_safe) ** 2) / denom_v if denom_v > 0.0 else float(df_e)
        v = max(1.0, v)
        f_star = float(stats.f.ppf(1.0 - alpha / 2.0, df_r, v))
        f_dstar = float(stats.f.ppf(1.0 - alpha / 2.0, v, df_r))
        lo = (n * (ms_r - f_star * ms_e_safe)) / (
            f_star * (k * ms_c + (k * n - k - n) * ms_e_safe) + n * ms_r
        )
        hi = (n * (f_dstar * ms_r - ms_e_safe)) / (
            k * ms_c + (k * n - k - n) * ms_e_safe + n * f_dstar * ms_r
        )
        return float(np.clip(lo, -1.0, 1.0)), float(np.clip(hi, -1.0, 1.0))

    # ICC(2,k) Satterthwaite CI (McGraw & Wong, 1996)
    def _satterthwaite_ci_2_k(rho_k: float) -> tuple[float, float]:
        if rho_k >= 1.0 - 1e-12:
            if ms_c <= eps:
                return 1.0, 1.0
            rho_s = 1.0 - 1e-9
        else:
            rho_s = rho_k
        c = rho_s / (n * (1.0 - rho_s))
        d = 1.0 + (rho_s * (n - 1.0)) / (n * (1.0 - rho_s))
        denom_v = ((c * ms_c) ** 2) / df_c + ((d * ms_e_safe) ** 2) / df_e
        v = ((c * ms_c + d * ms_e_safe) ** 2) / denom_v if denom_v > 0.0 else float(df_e)
        v = max(1.0, v)
        f_star = float(stats.f.ppf(1.0 - alpha / 2.0, df_r, v))
        f_dstar = float(stats.f.ppf(1.0 - alpha / 2.0, v, df_r))
        lo = (n * (ms_r - f_star * ms_e_safe)) / (f_star * (ms_c - ms_e_safe) + n * ms_r)
        hi = (n * (f_dstar * ms_r - ms_e_safe)) / (ms_c - ms_e_safe + n * f_dstar * ms_r)
        return float(np.clip(lo, -1.0, 1.0)), float(np.clip(hi, -1.0, 1.0))

    icc21_lo, icc21_hi = _satterthwaite_ci_2_1(icc_2_1)
    icc2k_lo, icc2k_hi = _satterthwaite_ci_2_k(icc_2_k)

    return {
        "icc_2_1": float(icc_2_1),
        "icc_2_1_ci_low": icc21_lo,
        "icc_2_1_ci_high": icc21_hi,
        "icc_2_k": float(icc_2_k),
        "icc_2_k_ci_low": icc2k_lo,
        "icc_2_k_ci_high": icc2k_hi,
        "icc_3_1": float(icc_3_1),
        "icc_3_1_ci_low": float(np.clip(icc31_lo, -1.0, 1.0)),
        "icc_3_1_ci_high": float(np.clip(icc31_hi, -1.0, 1.0)),
        "icc_3_k": float(icc_3_k),
        "icc_3_k_ci_low": float(np.clip(icc3k_lo, -1.0, 1.0)),
        "icc_3_k_ci_high": float(np.clip(icc3k_hi, -1.0, 1.0)),
    }


def _valid_dim_df(df_clean: pd.DataFrame, dimension: str) -> pd.DataFrame:
    insuff_col = f"{dimension}_insufficient"
    mask = (df_clean[insuff_col] != True) & df_clean[dimension].notna()  # noqa: E712
    return df_clean[mask].copy()


def compute_reliability(
    df_clean: pd.DataFrame,
    dimension: str,
    by_stratum: bool = False,
) -> pd.DataFrame:
    """Compute test-retest ICC(2,1), ICC(2,k), ICC(3,1), ICC(3,k), CIs, and within-item SD."""
    valid = _valid_dim_df(df_clean, dimension)
    if valid.empty:
        return pd.DataFrame()

    group_cols = ["model_id", "condition"] + (["stratum"] if by_stratum else [])
    rows: list[dict[str, Any]] = []
    for keys, grp in valid.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        pivot = grp.pivot_table(
            index="image_id",
            columns="replication_idx",
            values=dimension,
            aggfunc="mean",
        )
        complete = pivot.dropna(axis=0, how="any")
        n_complete = int(complete.shape[0])
        k_reps = int(pivot.shape[1])

        if n_complete >= 2 and k_reps >= 2:
            icc_res = compute_icc_metrics(complete.to_numpy(dtype=float))
            within_sd = float(complete.std(axis=1, ddof=1).mean())
        else:
            icc_res = _nan_icc_result()
            within_sd = (
                float(pivot.dropna(thresh=2).std(axis=1, ddof=1).mean())
                if k_reps >= 2 and not pivot.dropna(thresh=2).empty
                else float("nan")
            )

        rec: dict[str, Any] = {
            "dimension": dimension,
            "model_id": keys[0],
            "condition": keys[1],
            **({"stratum": keys[2]} if by_stratum else {}),
            "n_complete_items": n_complete,
            "k_replications": k_reps,
            **icc_res,
            "icc_2_1_class": koo_li_class(icc_res["icc_2_1"]),
            "icc_3_1_class": koo_li_class(icc_res["icc_3_1"]),
            "sb_runs_for_090": spearman_brown_runs_for_target(icc_res["icc_3_1"], target=0.90),
            "mean_within_sd": within_sd,
        }
        rows.append(rec)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Validity vs. OASIS Human Norms
# ---------------------------------------------------------------------------


def compute_validity(
    df_clean: pd.DataFrame,
    dimension: str,
    by_stratum: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute r, rho, Lin's CCC, nMAE, RMSE, and signed bias with 95% bootstrap CIs."""
    valid = _valid_dim_df(df_clean, dimension)
    if valid.empty:
        return pd.DataFrame()

    vlm_norm_col = f"norm_vlm_{dimension}"
    oasis_norm_col = f"norm_oasis_{dimension}"

    group_cols = ["model_id", "condition"] + (["stratum"] if by_stratum else [])
    rows: list[dict[str, Any]] = []
    for keys, grp in valid.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        item_df = (
            grp.groupby("image_id", as_index=False)
            .agg(
                vlm_norm=(vlm_norm_col, "mean"),
                oasis_norm=(oasis_norm_col, "mean"),
            )
            .dropna()
        )
        n_items = int(len(item_df))
        x = item_df["vlm_norm"].to_numpy(dtype=float)
        y = item_df["oasis_norm"].to_numpy(dtype=float)

        r_val = safe_pearsonr(x, y)
        rho_val = safe_spearmanr(x, y)
        ccc_val = lins_ccc(x, y)
        nmae_val = float(np.mean(np.abs(x - y))) if n_items else float("nan")
        rmse_val = float(np.sqrt(np.mean((x - y) ** 2))) if n_items else float("nan")
        bias_val = float(np.mean(x - y)) if n_items else float("nan")

        r_lo, r_hi = bootstrap_ci(safe_pearsonr, x, y, n_boot=n_boot, seed=seed)
        ccc_lo, ccc_hi = bootstrap_ci(lins_ccc, x, y, n_boot=n_boot, seed=seed)
        nmae_lo, nmae_hi = bootstrap_ci(
            lambda a, b: float(np.mean(np.abs(a - b))), x, y, n_boot=n_boot, seed=seed
        )
        bias_lo, bias_hi = bootstrap_ci(
            lambda a, b: float(np.mean(a - b)), x, y, n_boot=n_boot, seed=seed
        )

        rows.append(
            {
                "dimension": dimension,
                "model_id": keys[0],
                "condition": keys[1],
                **({"stratum": keys[2]} if by_stratum else {}),
                "n_images": n_items,
                "pearson_r": r_val,
                "pearson_r_ci_low": r_lo,
                "pearson_r_ci_high": r_hi,
                "spearman_rho": rho_val,
                "lins_ccc": ccc_val,
                "lins_ccc_ci_low": ccc_lo,
                "lins_ccc_ci_high": ccc_hi,
                "nmae": nmae_val,
                "nmae_ci_low": nmae_lo,
                "nmae_ci_high": nmae_hi,
                "rmse": rmse_val,
                "bias": bias_val,
                "bias_ci_low": bias_lo,
                "bias_ci_high": bias_hi,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# W0 vs. W1 Paired Comparison
# ---------------------------------------------------------------------------


def compute_w0_vs_w1_paired(
    df_clean: pd.DataFrame,
    dimension: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare W1 vs W0 per-image absolute error (nMAE) and within-item SD."""
    valid = _valid_dim_df(df_clean, dimension)
    if valid.empty:
        return pd.DataFrame()

    vlm_norm_col = f"norm_vlm_{dimension}"
    oasis_norm_col = f"norm_oasis_{dimension}"

    rows: list[dict[str, Any]] = []
    for model_id, m_grp in valid.groupby("model_id", sort=True):
        w0 = m_grp[m_grp["condition"] == "W0"]
        w1 = m_grp[m_grp["condition"] == "W1"]
        if w0.empty or w1.empty:
            continue

        def _item_stats(sub: pd.DataFrame) -> pd.DataFrame:
            agg = sub.groupby("image_id", as_index=False).agg(
                vlm_mean=(vlm_norm_col, "mean"),
                oasis_norm=(oasis_norm_col, "mean"),
                within_sd=(dimension, lambda s: float(np.std(s, ddof=1)) if len(s) >= 2 else np.nan),
            )
            agg["abs_err"] = (agg["vlm_mean"] - agg["oasis_norm"]).abs()
            return agg

        s0 = _item_stats(w0)
        s1 = _item_stats(w1)
        merged = pd.merge(s0, s1, on="image_id", suffixes=("_w0", "_w1"))
        if merged.empty:
            continue

        delta_err = (merged["abs_err_w1"] - merged["abs_err_w0"]).to_numpy(dtype=float)
        err_lo, err_hi = bootstrap_ci(lambda d: float(np.mean(d)), delta_err, n_boot=n_boot, seed=seed)

        sd_pair = merged[["within_sd_w0", "within_sd_w1"]].dropna()
        if not sd_pair.empty:
            delta_sd = (sd_pair["within_sd_w1"] - sd_pair["within_sd_w0"]).to_numpy(dtype=float)
            mean_delta_sd = float(np.mean(delta_sd))
            p_sd = safe_wilcoxon(delta_sd)
            sd_lo, sd_hi = bootstrap_ci(
                lambda d: float(np.mean(d)), delta_sd, n_boot=n_boot, seed=seed
            )
        else:
            mean_delta_sd, p_sd, sd_lo, sd_hi = float("nan"), float("nan"), float("nan"), float("nan")

        rows.append(
            {
                "dimension": dimension,
                "model_id": model_id,
                "n_paired_images": int(len(merged)),
                "w0_nmae": float(merged["abs_err_w0"].mean()),
                "w1_nmae": float(merged["abs_err_w1"].mean()),
                "delta_nmae_w1_minus_w0": float(np.mean(delta_err)),
                "delta_nmae_ci_low": err_lo,
                "delta_nmae_ci_high": err_hi,
                "wilcoxon_p_nmae": safe_wilcoxon(delta_err),
                "w0_mean_sd": float(sd_pair["within_sd_w0"].mean()) if not sd_pair.empty else float("nan"),
                "w1_mean_sd": float(sd_pair["within_sd_w1"].mean()) if not sd_pair.empty else float("nan"),
                "delta_sd_w1_minus_w0": mean_delta_sd,
                "delta_sd_ci_low": sd_lo,
                "delta_sd_ci_high": sd_hi,
                "wilcoxon_p_sd": p_sd,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Temporal Drift
# ---------------------------------------------------------------------------


def compute_temporal_drift(df_clean: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Compare earliest-date vs later-date replications when >=2 calendar dates exist."""
    valid = _valid_dim_df(df_clean, dimension)
    if valid.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (model_id, condition), grp in valid.groupby(["model_id", "condition"], sort=True):
        dates = sorted(str(d) for d in grp["calendar_date"].dropna().unique())
        if len(dates) < 2:
            rows.append(
                {
                    "dimension": dimension,
                    "model_id": model_id,
                    "condition": condition,
                    "status": "insufficient_dates",
                    "n_dates": len(dates),
                    "early_date": dates[0] if dates else None,
                    "late_dates": None,
                    "n_paired_images": 0,
                    "mean_diff_late_minus_early": float("nan"),
                    "mae_raw": float("nan"),
                    "pearson_r": float("nan"),
                    "wilcoxon_p": float("nan"),
                }
            )
            continue

        early_date = dates[0]
        late_dates = dates[1:]
        early_means = grp[grp["calendar_date"] == early_date].groupby("image_id")[dimension].mean()
        late_means = grp[grp["calendar_date"].isin(late_dates)].groupby("image_id")[dimension].mean()
        paired = pd.DataFrame({"early": early_means, "late": late_means}).dropna()

        if paired.empty:
            rows.append(
                {
                    "dimension": dimension,
                    "model_id": model_id,
                    "condition": condition,
                    "status": "no_overlapping_images",
                    "n_dates": len(dates),
                    "early_date": early_date,
                    "late_dates": ",".join(late_dates),
                    "n_paired_images": 0,
                    "mean_diff_late_minus_early": float("nan"),
                    "mae_raw": float("nan"),
                    "pearson_r": float("nan"),
                    "wilcoxon_p": float("nan"),
                }
            )
            continue

        diffs = (paired["late"] - paired["early"]).to_numpy(dtype=float)
        rows.append(
            {
                "dimension": dimension,
                "model_id": model_id,
                "condition": condition,
                "status": "ok",
                "n_dates": len(dates),
                "early_date": early_date,
                "late_dates": ",".join(late_dates),
                "n_paired_images": int(len(paired)),
                "mean_diff_late_minus_early": float(np.mean(diffs)),
                "mae_raw": float(np.mean(np.abs(diffs))),
                "pearson_r": safe_pearsonr(paired["early"], paired["late"]),
                "wilcoxon_p": safe_wilcoxon(diffs),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cross-Model Agreement & Calibration
# ---------------------------------------------------------------------------


def compute_cross_model_agreement(
    df_clean: pd.DataFrame,
    dimension: str,
    by_stratum: bool = False,
) -> pd.DataFrame:
    """Compare every pair of models per condition on common valid images."""
    valid = _valid_dim_df(df_clean, dimension)
    if valid.empty:
        return pd.DataFrame()

    group_cols = ["condition"] + (["stratum"] if by_stratum else [])
    rows: list[dict[str, Any]] = []
    for keys, grp in valid.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        models = sorted(grp["model_id"].dropna().unique())
        if len(models) < 2:
            continue

        for m1, m2 in combinations(models, 2):
            g1 = grp[grp["model_id"] == m1]
            g2 = grp[grp["model_id"] == m2]
            common_ids = sorted(set(g1["image_id"]).intersection(set(g2["image_id"])))
            if not common_ids:
                continue

            s1 = g1[g1["image_id"].isin(common_ids)].groupby("image_id")[dimension]
            s2 = g2[g2["image_id"].isin(common_ids)].groupby("image_id")[dimension]
            med1 = s1.median().reindex(common_ids)
            med2 = s2.median().reindex(common_ids)
            mean1 = s1.mean().reindex(common_ids)
            mean2 = s2.mean().reindex(common_ids)

            # Median pairwise MAE across all k1 x k2 run pairs per image
            g1_by_img = {img: sub[dimension].to_numpy(dtype=float) for img, sub in g1.groupby("image_id")}
            g2_by_img = {img: sub[dimension].to_numpy(dtype=float) for img, sub in g2.groupby("image_id")}
            pairwise_medians = [
                float(np.median(np.abs(g1_by_img[img][:, None] - g2_by_img[img][None, :])))
                for img in common_ids
            ]

            mae_med_raw = float(np.mean(np.abs(med1 - med2)))
            mae_mean_raw = float(np.mean(np.abs(mean1 - mean2)))
            nmae_median = mae_med_raw / VLM_RANGE
            nmae_mean = mae_mean_raw / VLM_RANGE
            pairwise_mae_raw = float(np.mean(pairwise_medians))
            pairwise_nmae = pairwise_mae_raw / VLM_RANGE
            bias_raw = float(np.mean(med1 - med2))
            bias_norm = bias_raw / VLM_RANGE

            mat = np.column_stack([med1.to_numpy(dtype=float), med2.to_numpy(dtype=float)])
            icc_res = compute_icc_metrics(mat)

            rows.append(
                {
                    "dimension": dimension,
                    "condition": keys[0],
                    **({"stratum": keys[1]} if by_stratum else {}),
                    "model_1": m1,
                    "model_2": m2,
                    "n_common_images": len(common_ids),
                    "nmae_median": nmae_median,
                    "nmae_mean": nmae_mean,
                    "pairwise_mae_raw": pairwise_mae_raw,
                    "pairwise_nmae": pairwise_nmae,
                    "nmae_class": nmae_class(nmae_median),
                    "bias_raw_m1_minus_m2": bias_raw,
                    "bias_norm_m1_minus_m2": bias_norm,
                    "icc_2_1": icc_res["icc_2_1"],
                    "icc_2_1_ci_low": icc_res["icc_2_1_ci_low"],
                    "icc_2_1_ci_high": icc_res["icc_2_1_ci_high"],
                    "icc_3_1": icc_res["icc_3_1"],
                    "icc_3_1_ci_low": icc_res["icc_3_1_ci_low"],
                    "icc_3_1_ci_high": icc_res["icc_3_1_ci_high"],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Operational Decision Stability (SHOW / BLUR / DEFER_TO_USER)
# ---------------------------------------------------------------------------


def classify_decision(
    valence: float | None,
    arousal: float | None,
    valence_insufficient: Any,
    arousal_insufficient: Any,
    *,
    blur_valence_max: float = 3.0,
    blur_combo_valence_max: float = 4.0,
    blur_combo_arousal_min: float = 7.0,
) -> str:
    """Apply operational content-filter decision rule on raw 1-10 ratings."""
    if (
        valence_insufficient is True
        or arousal_insufficient is True
        or valence is None
        or arousal is None
        or not np.isfinite(valence)
        or not np.isfinite(arousal)
    ):
        return "DEFER_TO_USER"
    if valence <= blur_valence_max or (
        valence <= blur_combo_valence_max and arousal >= blur_combo_arousal_min
    ):
        return "BLUR"
    return "SHOW"


def _image_consensus_decision(
    grp: pd.DataFrame,
    *,
    blur_valence_max: float,
    blur_combo_valence_max: float,
    blur_combo_arousal_min: float,
) -> str:
    """Assign image-level consensus decision: DEFER if >=50% abstained, else median rule."""
    n_runs = len(grp)
    if n_runs == 0:
        return "DEFER_TO_USER"
    is_abstained = (
        (grp["valence_insufficient"] == True)  # noqa: E712
        | (grp["arousal_insufficient"] == True)  # noqa: E712
        | grp["valence"].isna()
        | grp["arousal"].isna()
    )
    if is_abstained.sum() / n_runs >= 0.5:
        return "DEFER_TO_USER"
    valid_runs = grp[~is_abstained]
    med_v = float(valid_runs["valence"].median())
    med_a = float(valid_runs["arousal"].median())
    return classify_decision(
        med_v,
        med_a,
        False,
        False,
        blur_valence_max=blur_valence_max,
        blur_combo_valence_max=blur_combo_valence_max,
        blur_combo_arousal_min=blur_combo_arousal_min,
    )


def compute_decision_stability(
    df_clean: pd.DataFrame,
    *,
    blur_valence_max: float = 3.0,
    blur_combo_valence_max: float = 4.0,
    blur_combo_arousal_min: float = 7.0,
) -> dict[str, pd.DataFrame]:
    """Compute Within-Model DFR and Cross-Model Decision Disagreement overall & by stratum."""
    if df_clean.empty:
        empty = pd.DataFrame()
        return {
            "within_model": empty,
            "within_model_by_stratum": empty,
            "cross_model": empty,
            "cross_model_by_stratum": empty,
        }

    work = df_clean.copy()
    work["run_decision"] = [
        classify_decision(
            v,
            a,
            vi,
            ai,
            blur_valence_max=blur_valence_max,
            blur_combo_valence_max=blur_combo_valence_max,
            blur_combo_arousal_min=blur_combo_arousal_min,
        )
        for v, a, vi, ai in zip(
            work["valence"],
            work["arousal"],
            work["valence_insufficient"],
            work["arousal_insufficient"],
        )
    ]

    # Image-level consensus & flip flag per (model_id, condition, image_id)
    img_rows: list[dict[str, Any]] = []
    for (model_id, condition, image_id), grp in work.groupby(
        ["model_id", "condition", "image_id"], sort=True
    ):
        stratum = grp["stratum"].iloc[0]
        unique_decisions = grp["run_decision"].nunique()
        consensus = _image_consensus_decision(
            grp,
            blur_valence_max=blur_valence_max,
            blur_combo_valence_max=blur_combo_valence_max,
            blur_combo_arousal_min=blur_combo_arousal_min,
        )
        img_rows.append(
            {
                "model_id": model_id,
                "condition": condition,
                "image_id": image_id,
                "stratum": stratum,
                "n_runs": len(grp),
                "has_flip": len(grp) >= 2 and unique_decisions > 1,
                "consensus_decision": consensus,
            }
        )
    img_df = pd.DataFrame(img_rows)

    def _agg_within(df_in: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        out: list[dict[str, Any]] = []
        for keys, grp in df_in.groupby(cols, dropna=False, sort=True):
            if not isinstance(keys, tuple):
                keys = (keys,)
            n_img = len(grp)
            multi = grp[grp["n_runs"] >= 2]
            dfr_pct = (100.0 * multi["has_flip"].sum() / len(multi)) if not multi.empty else float("nan")
            row = dict(zip(cols, keys))
            row.update(
                {
                    "n_images": n_img,
                    "dfr_pct": float(dfr_pct),
                    "blur_pct": float(100.0 * (grp["consensus_decision"] == "BLUR").sum() / n_img),
                    "show_pct": float(100.0 * (grp["consensus_decision"] == "SHOW").sum() / n_img),
                    "defer_pct": float(100.0 * (grp["consensus_decision"] == "DEFER_TO_USER").sum() / n_img),
                }
            )
            out.append(row)
        return pd.DataFrame(out)

    within_model = _agg_within(img_df, ["model_id", "condition"])
    within_by_stratum = _agg_within(img_df, ["model_id", "condition", "stratum"])

    # Cross-model disagreement
    cross_rows: list[dict[str, Any]] = []
    for condition, c_grp in img_df.groupby("condition", sort=True):
        models = sorted(c_grp["model_id"].unique())
        if len(models) < 2:
            continue
        for m1, m2 in combinations(models, 2):
            p1 = c_grp[c_grp["model_id"] == m1].set_index("image_id")
            p2 = c_grp[c_grp["model_id"] == m2].set_index("image_id")
            common = sorted(set(p1.index).intersection(set(p2.index)))
            if not common:
                continue
            for img in common:
                cross_rows.append(
                    {
                        "condition": condition,
                        "model_1": m1,
                        "model_2": m2,
                        "image_id": img,
                        "stratum": p1.loc[img, "stratum"],
                        "d1": p1.loc[img, "consensus_decision"],
                        "d2": p2.loc[img, "consensus_decision"],
                        "disagree": p1.loc[img, "consensus_decision"] != p2.loc[img, "consensus_decision"],
                    }
                )

    cross_df = pd.DataFrame(cross_rows)
    if cross_df.empty:
        cross_model = pd.DataFrame()
        cross_by_stratum = pd.DataFrame()
    else:
        def _agg_cross(df_in: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
            out: list[dict[str, Any]] = []
            for keys, grp in df_in.groupby(cols, dropna=False, sort=True):
                if not isinstance(keys, tuple):
                    keys = (keys,)
                row = dict(zip(cols, keys))
                row.update(
                    {
                        "n_common_images": int(len(grp)),
                        "disagreement_pct": float(100.0 * grp["disagree"].mean()),
                    }
                )
                out.append(row)
            return pd.DataFrame(out)

        cross_model = _agg_cross(cross_df, ["condition", "model_1", "model_2"])
        cross_by_stratum = _agg_cross(cross_df, ["condition", "model_1", "model_2", "stratum"])

    return {
        "within_model": within_model,
        "within_model_by_stratum": within_by_stratum,
        "cross_model": cross_model,
        "cross_model_by_stratum": cross_by_stratum,
    }


# ---------------------------------------------------------------------------
# Common-Subset Filter & Outlier Inspector
# ---------------------------------------------------------------------------


def filter_common_subset(
    df_clean: pd.DataFrame,
    dimension: str | None = None,
) -> pd.DataFrame:
    """Restrict df_clean to image_ids valid across every (model_id, condition) pair."""
    if df_clean.empty:
        return df_clean.copy()

    work = df_clean.copy()
    if dimension in ("valence", "arousal"):
        work = _valid_dim_df(work, dimension)
    else:
        mask = (
            (work["valence_insufficient"] != True)  # noqa: E712
            & (work["arousal_insufficient"] != True)  # noqa: E712
            & work["valence"].notna()
            & work["arousal"].notna()
        )
        work = work[mask]

    if work.empty:
        return work

    groups = list(work.groupby(["model_id", "condition"], sort=False))
    if not groups:
        return work
    common_ids = set(groups[0][1]["image_id"])
    for _, grp in groups[1:]:
        common_ids &= set(grp["image_id"])
    return work[work["image_id"].isin(common_ids)].reset_index(drop=True)


def compute_outliers(
    df_clean: pd.DataFrame,
    dimension: str,
    top_n: int = 15,
) -> pd.DataFrame:
    """Return top-N largest |norm_vlm - norm_oasis| discrepancies with visual_cue."""
    valid = _valid_dim_df(df_clean, dimension)
    if valid.empty:
        return pd.DataFrame()

    vlm_norm_col = f"norm_vlm_{dimension}"
    oasis_norm_col = f"norm_oasis_{dimension}"
    oasis_raw_col = f"oasis_{dimension}_mean"

    agg = (
        valid.groupby(["model_id", "condition", "image_id", "filename", "stratum"], as_index=False)
        .agg(
            vlm_mean=(dimension, "mean"),
            vlm_norm=(vlm_norm_col, "mean"),
            oasis_mean=(oasis_raw_col, "mean"),
            oasis_norm=(oasis_norm_col, "mean"),
            visual_cue=("visual_cue", "first"),
        )
    )
    agg["abs_norm_error"] = (agg["vlm_norm"] - agg["oasis_norm"]).abs()
    agg["signed_norm_bias"] = agg["vlm_norm"] - agg["oasis_norm"]
    return agg.sort_values("abs_norm_error", ascending=False).head(top_n).reset_index(drop=True)
