"""Interactive Marimo cyberpsychometric report for OASIS VLM audit runs."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="wide")


@app.cell
def _():
    import io
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns

    _nb_dir = mo.notebook_dir()
    project_root = _nb_dir.parent if _nb_dir is not None else Path.cwd()
    if not (project_root / "analysis").is_dir() and (Path.cwd() / "analysis").is_dir():
        project_root = Path.cwd()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from analysis.metrics import (
        compute_abstention_by_stratum,
        compute_audit_summary,
        compute_cross_model_agreement,
        compute_decision_stability,
        compute_outliers,
        compute_reliability,
        compute_temporal_drift,
        compute_validity,
        compute_w0_vs_w1_paired,
        filter_common_subset,
        load_runs,
    )

    sns.set_theme(style="whitegrid", context="notebook")
    return (
        compute_abstention_by_stratum,
        compute_audit_summary,
        compute_cross_model_agreement,
        compute_decision_stability,
        compute_outliers,
        compute_reliability,
        compute_temporal_drift,
        compute_validity,
        compute_w0_vs_w1_paired,
        filter_common_subset,
        io,
        load_runs,
        mo,
        np,
        pd,
        plt,
        project_root,
        sns,
    )


@app.cell
def _(mo, project_root):
    runs_dir = project_root / "runs"
    all_jsonl = sorted(p.name for p in runs_dir.glob("*.jsonl")) if runs_dir.is_dir() else []
    non_smoke = [name for name in all_jsonl if not name.startswith("smoke_")]
    default_files = non_smoke if non_smoke else all_jsonl

    file_selector = mo.ui.multiselect(
        options=all_jsonl,
        value=default_files,
        label="Run JSONL files (runs/)",
    )
    export_figs_btn = mo.ui.run_button(label="Export Figures -> reports/figures/")
    export_tables_btn = mo.ui.run_button(label="Export Tables -> reports/tables/")

    mo.vstack(
        [
            mo.md("# OASIS VLM Cyberpsychometric Audit Report"),
            mo.hstack([file_selector, export_figs_btn, export_tables_btn], justify="start", gap=1.5),
        ]
    )
    return export_figs_btn, export_tables_btn, file_selector, runs_dir


@app.cell
def _(file_selector, load_runs, mo, pd, runs_dir):
    selected_paths = [runs_dir / name for name in file_selector.value]
    if selected_paths:
        df_raw_all, df_clean_all = load_runs(selected_paths)
    else:
        df_raw_all, df_clean_all = pd.DataFrame(), pd.DataFrame()

    models_avail = (
        sorted(df_raw_all["model_id"].dropna().unique().tolist()) if not df_raw_all.empty else []
    )
    conditions_avail = (
        sorted(df_raw_all["condition"].dropna().unique().tolist()) if not df_raw_all.empty else []
    )
    strata_avail = (
        sorted(df_raw_all["stratum"].dropna().unique().tolist()) if not df_raw_all.empty else []
    )

    model_selector = mo.ui.multiselect(
        options=models_avail, value=models_avail, label="Models"
    )
    condition_selector = mo.ui.multiselect(
        options=conditions_avail, value=conditions_avail, label="Conditions"
    )
    common_subset_switch = mo.ui.switch(label="Common image subset only", value=False)
    stratum_dropdown = mo.ui.dropdown(
        options=["All"] + strata_avail, value="All", label="Stratum filter"
    )

    blur_val_slider = mo.ui.slider(1, 6, value=3, step=1, label="BLUR if Valence <=")
    blur_combo_val_slider = mo.ui.slider(1, 6, value=4, step=1, label="Combo BLUR Valence <=")
    blur_combo_aro_slider = mo.ui.slider(4, 10, value=7, step=1, label="Combo BLUR Arousal >=")

    mo.vstack(
        [
            mo.hstack(
                [model_selector, condition_selector, stratum_dropdown, common_subset_switch],
                justify="start",
                gap=1.5,
            ),
            mo.hstack(
                [blur_val_slider, blur_combo_val_slider, blur_combo_aro_slider],
                justify="start",
                gap=1.5,
            ),
        ]
    )
    return (
        blur_combo_aro_slider,
        blur_combo_val_slider,
        blur_val_slider,
        common_subset_switch,
        condition_selector,
        df_clean_all,
        df_raw_all,
        model_selector,
        stratum_dropdown,
    )


@app.cell
def _(
    common_subset_switch,
    condition_selector,
    df_clean_all,
    df_raw_all,
    filter_common_subset,
    model_selector,
    pd,
    stratum_dropdown,
):
    if df_raw_all.empty or not model_selector.value or not condition_selector.value:
        df_raw = pd.DataFrame()
        df_clean = pd.DataFrame()
    else:
        raw_mask = df_raw_all["model_id"].isin(model_selector.value) & df_raw_all["condition"].isin(
            condition_selector.value
        )
        clean_mask = df_clean_all["model_id"].isin(model_selector.value) & df_clean_all[
            "condition"
        ].isin(condition_selector.value)

        if stratum_dropdown.value != "All":
            raw_mask &= df_raw_all["stratum"] == stratum_dropdown.value
            clean_mask &= df_clean_all["stratum"] == stratum_dropdown.value

        df_raw = df_raw_all[raw_mask].reset_index(drop=True)
        df_clean = df_clean_all[clean_mask].reset_index(drop=True)
        if common_subset_switch.value and not df_clean.empty:
            df_clean = filter_common_subset(df_clean)

    return df_clean, df_raw


@app.cell
def _(export_figs_btn, io, mo, plt, project_root):
    def render_and_maybe_save(fig, filename: str):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        if export_figs_btn.value:
            fig_dir = project_root / "reports/figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(fig_dir / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return mo.image(buf.getvalue())

    return (render_and_maybe_save,)


@app.cell
def _(compute_abstention_by_stratum, compute_audit_summary, df_clean, df_raw, mo):
    mo.stop(df_raw.empty, mo.callout("Select at least one JSONL file, model, and condition.", kind="warn"))

    audit_df = compute_audit_summary(df_raw)
    abstention_df = compute_abstention_by_stratum(df_clean)

    mo.vstack(
        [
            mo.md("## 1. Run Coverage & Integrity Audit"),
            mo.ui.table(audit_df.round(2), selection=None),
            mo.md("### Abstention Rates by Stratum"),
            mo.ui.table(abstention_df.round(2), selection=None),
        ]
    )
    return abstention_df, audit_df


@app.cell
def _(compute_validity, df_clean, mo, pd, plt, render_and_maybe_save, sns):
    val_validity = compute_validity(df_clean, "valence")
    aro_validity = compute_validity(df_clean, "arousal")
    validity_df = pd.concat([val_validity, aro_validity], ignore_index=True)

    val_strat = compute_validity(df_clean, "valence", by_stratum=True)
    aro_strat = compute_validity(df_clean, "arousal", by_stratum=True)
    validity_strat_df = pd.concat([val_strat, aro_strat], ignore_index=True)

    _fig, _axes = plt.subplots(1, 2, figsize=(12, 5))
    for _ax, _dim in zip(_axes, ("valence", "arousal")):
        _sub = df_clean[
            (df_clean[f"{_dim}_insufficient"] != True) & df_clean[_dim].notna()  # noqa: E712
        ]
        if not _sub.empty:
            _agg = _sub.groupby(["model_id", "condition", "image_id", "stratum"], as_index=False).agg(
                vlm_norm=(f"norm_vlm_{_dim}", "mean"),
                oasis_norm=(f"norm_oasis_{_dim}", "mean"),
            )
            sns.scatterplot(
                data=_agg,
                x="oasis_norm",
                y="vlm_norm",
                hue="stratum",
                style="model_id",
                alpha=0.75,
                ax=_ax,
            )
        _ax.plot([0, 1], [0, 1], ls="--", color="black", linewidth=1)
        _ax.set_xlim(-0.03, 1.03)
        _ax.set_ylim(-0.03, 1.03)
        _ax.set_title(f"{_dim.capitalize()}: VLM vs. OASIS (0–1 Normalized)")
        _ax.set_xlabel("OASIS Human Norm (0–1)")
        _ax.set_ylabel("VLM Mean Rating (0–1)")
    _fig.tight_layout()
    validity_plot = render_and_maybe_save(_fig, "human_norm_validity.png")

    mo.vstack(
        [
            mo.md("## 2. Human-Norm Validity"),
            mo.ui.table(validity_df.round(3), selection=None),
            validity_plot,
            mo.md("### Stratified Validity Breakdown"),
            mo.ui.table(validity_strat_df.round(3), selection=None),
        ]
    )
    return validity_df, validity_strat_df


@app.cell
def _(compute_reliability, df_clean, mo, np, pd, plt, render_and_maybe_save, sns):
    rel_val = compute_reliability(df_clean, "valence")
    rel_aro = compute_reliability(df_clean, "arousal")
    reliability_df = pd.concat([rel_val, rel_aro], ignore_index=True)

    rel_val_s = compute_reliability(df_clean, "valence", by_stratum=True)
    rel_aro_s = compute_reliability(df_clean, "arousal", by_stratum=True)
    reliability_strat_df = pd.concat([rel_val_s, rel_aro_s], ignore_index=True)

    _sd_rows = []
    for _dim in ("valence", "arousal"):
        _sub = df_clean[
            (df_clean[f"{_dim}_insufficient"] != True) & df_clean[_dim].notna()  # noqa: E712
        ]
        if not _sub.empty:
            _per_img = (
                _sub.groupby(["model_id", "condition", "stratum", "image_id"], as_index=False)[_dim]
                .agg(within_sd=lambda s: float(np.std(s, ddof=1)) if len(s) >= 2 else np.nan)
                .dropna()
            )
            _per_img["dimension"] = _dim
            _sd_rows.append(_per_img)

    if _sd_rows:
        _sd_df = pd.concat(_sd_rows, ignore_index=True)
        _fig, _ax = plt.subplots(figsize=(10, 4.5))
        sns.boxplot(data=_sd_df, x="stratum", y="within_sd", hue="model_id", ax=_ax)
        _ax.set_title("Within-Item Test-Retest SD Across Strata")
        _ax.set_xlabel("Stratum")
        _ax.set_ylabel("Within-Item SD (1–10 scale)")
        _fig.tight_layout()
        rel_plot = render_and_maybe_save(_fig, "reliability_within_sd.png")
    else:
        rel_plot = mo.callout("Insufficient replications (>=2) for within-item SD plot.", kind="info")

    mo.vstack(
        [
            mo.md("## 3. Test-Retest Reliability (ICC 2,1 / 2,k / 3,1 / 3,k)"),
            mo.ui.table(reliability_df.round(3), selection=None),
            rel_plot,
            mo.md("### Stratified Reliability"),
            mo.ui.table(reliability_strat_df.round(3), selection=None),
        ]
    )
    return reliability_df, reliability_strat_df


@app.cell
def _(compute_cross_model_agreement, df_clean, mo, pd, plt, render_and_maybe_save, sns):
    cma_val = compute_cross_model_agreement(df_clean, "valence")
    cma_aro = compute_cross_model_agreement(df_clean, "arousal")
    cross_model_df = pd.concat([cma_val, cma_aro], ignore_index=True)

    if cross_model_df.empty:
        cma_view = mo.callout("Select >= 2 models to compute cross-model agreement.", kind="info")
    else:
        _first_pair = cross_model_df.iloc[0]
        _m1, _m2 = _first_pair["model_1"], _first_pair["model_2"]
        _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for _ax, _dim in zip(_axes, ("valence", "arousal")):
            _sub = df_clean[
                (df_clean[f"{_dim}_insufficient"] != True) & df_clean[_dim].notna()  # noqa: E712
            ]
            _med = _sub.groupby(["condition", "image_id", "model_id"], as_index=False)[_dim].median()
            _piv = _med.pivot_table(
                index=["condition", "image_id"], columns="model_id", values=_dim
            ).dropna()
            if _m1 in _piv.columns and _m2 in _piv.columns and not _piv.empty:
                _piv_reset = _piv.reset_index()
                sns.scatterplot(
                    data=_piv_reset, x=_m1, y=_m2, hue="condition", alpha=0.75, ax=_ax
                )
            _ax.plot([1, 10], [1, 10], ls="--", color="black", linewidth=1)
            _ax.set_xlim(0.5, 10.5)
            _ax.set_ylim(0.5, 10.5)
            _ax.set_title(f"{_dim.capitalize()} Calibration: {_m1} vs. {_m2}")
            _ax.set_xlabel(f"{_m1} (median)")
            _ax.set_ylabel(f"{_m2} (median)")
        _fig.tight_layout()
        cma_plot = render_and_maybe_save(_fig, "cross_model_calibration.png")
        cma_view = mo.vstack([mo.ui.table(cross_model_df.round(3), selection=None), cma_plot])

    mo.vstack([mo.md("## 4. Cross-Model Agreement & Calibration"), cma_view])
    return (cross_model_df,)


@app.cell
def _(compute_w0_vs_w1_paired, df_clean, mo, pd):
    w_val = compute_w0_vs_w1_paired(df_clean, "valence")
    w_aro = compute_w0_vs_w1_paired(df_clean, "arousal")
    w0_w1_df = pd.concat([w_val, w_aro], ignore_index=True)

    view = (
        mo.ui.table(w0_w1_df.round(4), selection=None)
        if not w0_w1_df.empty
        else mo.callout("Select both W0 and W1 conditions to compute paired deltas.", kind="info")
    )
    mo.vstack([mo.md("## 5. W0 (Direct) vs. W1 (Visual-Cue CoT) Paired Effect"), view])
    return (w0_w1_df,)


@app.cell
def _(
    blur_combo_aro_slider,
    blur_combo_val_slider,
    blur_val_slider,
    compute_decision_stability,
    df_clean,
    mo,
    plt,
    render_and_maybe_save,
    sns,
):
    decision_res = compute_decision_stability(
        df_clean,
        blur_valence_max=float(blur_val_slider.value),
        blur_combo_valence_max=float(blur_combo_val_slider.value),
        blur_combo_arousal_min=float(blur_combo_aro_slider.value),
    )
    within_dec = decision_res["within_model"]
    within_dec_strat = decision_res["within_model_by_stratum"]
    cross_dec = decision_res["cross_model"]
    cross_dec_strat = decision_res["cross_model_by_stratum"]

    items = [
        mo.md("## 6. Operational Decision Stability & Abstention"),
        mo.md("### Within-Model Decision Flip Rate (DFR) & Consensus Mix"),
        mo.ui.table(within_dec.round(2), selection=None),
    ]
    if not within_dec_strat.empty:
        _fig, _ax = plt.subplots(figsize=(10, 4.5))
        sns.barplot(data=within_dec_strat, x="stratum", y="dfr_pct", hue="model_id", ax=_ax)
        _ax.set_title("Within-Model Decision Flip Rate (%) by Stratum")
        _ax.set_ylabel("Decision Flip Rate (%)")
        _ax.set_xlabel("Stratum")
        _fig.tight_layout()
        items.append(render_and_maybe_save(_fig, "decision_flip_rate_by_stratum.png"))
        items.append(mo.md("### Within-Model Decision Mix by Stratum"))
        items.append(mo.ui.table(within_dec_strat.round(2), selection=None))

    if not cross_dec.empty:
        items.append(mo.md("### Cross-Model Decision Disagreement"))
        items.append(mo.ui.table(cross_dec.round(2), selection=None))
        items.append(mo.ui.table(cross_dec_strat.round(2), selection=None))

    mo.vstack(items)
    return cross_dec, within_dec, within_dec_strat


@app.cell
def _(compute_temporal_drift, df_clean, mo, pd):
    td_val = compute_temporal_drift(df_clean, "valence")
    td_aro = compute_temporal_drift(df_clean, "arousal")
    drift_df = pd.concat([td_val, td_aro], ignore_index=True)

    has_multi_date = not drift_df.empty and (drift_df["status"] == "ok").any()
    if has_multi_date:
        drift_view = mo.ui.table(drift_df.round(3), selection=None)
    else:
        drift_view = mo.callout(
            "Temporal drift requires >= 2 distinct calendar_date values per (model_id, condition). "
            "Run Replication 4 on a later day to populate this check.",
            kind="info",
        )
    mo.vstack([mo.md("## 7. Temporal Drift Check"), drift_view])
    return (drift_df,)


@app.cell
def _(compute_outliers, df_clean, mo, pd, plt, render_and_maybe_save, sns):
    valid_both = df_clean[
        (df_clean["valence_insufficient"] != True)  # noqa: E712
        & (df_clean["arousal_insufficient"] != True)  # noqa: E712
        & df_clean["valence"].notna()
        & df_clean["arousal"].notna()
    ]

    if not valid_both.empty:
        img_means = valid_both.groupby(
            ["model_id", "image_id", "stratum"], as_index=False
        ).agg(
            vlm_val=("norm_vlm_valence", "mean"),
            vlm_aro=("norm_vlm_arousal", "mean"),
            oasis_val=("norm_oasis_valence", "mean"),
            oasis_aro=("norm_oasis_arousal", "mean"),
        )
        _fig, _ax = plt.subplots(figsize=(6.5, 6))
        _oasis_unique = img_means[["image_id", "oasis_val", "oasis_aro"]].drop_duplicates()
        _ax.scatter(
            _oasis_unique["oasis_val"],
            _oasis_unique["oasis_aro"],
            label="OASIS Human Norms",
            color="black",
            marker="x",
            s=45,
            alpha=0.8,
        )
        sns.scatterplot(
            data=img_means,
            x="vlm_val",
            y="vlm_aro",
            hue="model_id",
            alpha=0.7,
            ax=_ax,
        )
        _ax.axhline(0.5, ls=":", color="grey", linewidth=0.8)
        _ax.axvline(0.5, ls=":", color="grey", linewidth=0.8)
        _ax.set_xlim(-0.03, 1.03)
        _ax.set_ylim(-0.03, 1.03)
        _ax.set_title("Affective Circumplex (Normalized 0–1)")
        _ax.set_xlabel("Valence (0–1)")
        _ax.set_ylabel("Arousal (0–1)")
        _ax.legend()
        _fig.tight_layout()
        circumplex_plot = render_and_maybe_save(_fig, "affective_circumplex.png")
    else:
        circumplex_plot = mo.callout("No valid paired valence+arousal rows for circumplex.", kind="info")

    out_val = compute_outliers(df_clean, "valence", top_n=10)
    out_aro = compute_outliers(df_clean, "arousal", top_n=10)
    outliers_df = pd.concat(
        [out_val.assign(dimension="valence"), out_aro.assign(dimension="arousal")],
        ignore_index=True,
    ) if (not out_val.empty or not out_aro.empty) else pd.DataFrame()

    mo.vstack(
        [
            mo.md("## 8. Affective Circumplex & Outlier Inspector"),
            circumplex_plot,
            mo.md("### Top |VLM - OASIS| Discrepancies"),
            mo.ui.table(outliers_df.round(3), selection=None),
        ]
    )
    return (outliers_df,)


@app.cell
def _(
    audit_df,
    cross_dec,
    cross_model_df,
    drift_df,
    export_tables_btn,
    mo,
    project_root,
    reliability_df,
    validity_df,
    w0_w1_df,
    within_dec,
):
    if export_tables_btn.value:
        tables_dir = project_root / "reports/tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        exports = {
            "audit_summary": audit_df,
            "validity": validity_df,
            "reliability": reliability_df,
            "cross_model_agreement": cross_model_df,
            "w0_vs_w1": w0_w1_df,
            "decision_within_model": within_dec,
            "decision_cross_model": cross_dec,
            "temporal_drift": drift_df,
        }
        written = []
        for name, df_item in exports.items():
            if not df_item.empty:
                df_item.to_csv(tables_dir / f"{name}.csv", index=False)
                rounded = df_item.round(4)
                cols = list(rounded.columns)
                md_lines = [
                    "| " + " | ".join(str(c) for c in cols) + " |",
                    "| " + " | ".join("---" for _ in cols) + " |",
                ]
                for row_vals in rounded.itertuples(index=False, name=None):
                    md_lines.append("| " + " | ".join(str(v) for v in row_vals) + " |")
                (tables_dir / f"{name}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
                written.append(name)
        msg = mo.callout(
            f"Exported {len(written)} table(s) (CSV + Markdown) to reports/tables/.",
            kind="success",
        )
    else:
        msg = mo.md("")
    msg
    return


if __name__ == "__main__":
    app.run()
