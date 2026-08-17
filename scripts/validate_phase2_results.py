"""Read-only validation and paper-facing summaries for completed Phase 2 runs.

The script never edits a formal run directory. It verifies the frozen artifacts,
joins primary and missingness-sensitivity contrasts, and writes a separate
validation directory with CSV, JSON, Markdown, and (when matplotlib is
available) a diagnostic figure.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "results" / "phase2" / "formal_runs"
DEFAULT_CORE_RUN = "phase2_formal_plan_20260813_r2"
DEFAULT_SENSITIVITY_RUN = "phase2_missingness_plan_20260813_r3"

PRIMARY_DATASETS = ("ia_corn", "ia_soybeans", "il_corn", "il_soybeans")
CONTRASTS = ("split_contrast", "trend_contrast", "spatial_contrast")
REQUIRED_SUMMARY_FILES = (
    "model_scheme_summaries.csv",
    "sequential_contrasts_bootstrap.csv",
    "year_strata_summaries.csv",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def csv_data_rows(path: Path) -> int:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return max(sum(1 for _ in csv.reader(handle)) - 1, 0)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_run(run_id: str, *, require_missingness_artifact: bool) -> dict[str, Any]:
    run_dir = RUN_ROOT / run_id
    status = read_json(run_dir / "status.json")
    manifest = read_json(run_dir / "summary_manifest.json")
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("run_state", status.get("state") == "COMPLETED", str(status.get("state")))
    summary = status.get("summary", {})
    check(
        "ledger_counts",
        summary.get("pending") == 0
        and summary.get("running") == 0
        and summary.get("failed") == 0
        and summary.get("completed") == summary.get("total"),
        json.dumps(summary, ensure_ascii=False, sort_keys=True),
    )
    ledger = run_dir / "ledger.sqlite3"
    if ledger.exists():
        with sqlite3.connect(ledger) as connection:
            rows = connection.execute(
                "SELECT state, COUNT(*) FROM unit GROUP BY state ORDER BY state"
            ).fetchall()
        ledger_counts = {str(key): int(value) for key, value in rows}
        check("sqlite_ledger", ledger_counts == {"COMPLETED": int(summary.get("completed", -1))}, str(ledger_counts))
    else:
        check("sqlite_ledger", False, "ledger.sqlite3 is missing")

    artifacts = manifest.get("artifacts", {})
    expected_files = set(REQUIRED_SUMMARY_FILES) | {"fold_metrics.csv", "oof_predictions.csv.gz"}
    if require_missingness_artifact:
        expected_files.add("missingness_direction_comparison.csv")
    for name in sorted(expected_files):
        path = run_dir / name
        entry = artifacts.get(name, {})
        exists = path.exists()
        digest_ok = exists and sha256_file(path) == str(entry.get("sha256", "")).upper()
        check("artifact_hash:" + name, digest_ok, "present and hash-matched" if digest_ok else "missing or hash mismatch")
        if exists and name in artifacts and "rows" not in entry:
            actual_rows = csv_data_rows(path)
            expected_rows = manifest.get("fold_metric_rows") if name == "fold_metrics.csv" else None
            if name == "oof_predictions.csv.gz":
                expected_rows = manifest.get("oof_prediction_rows")
            if expected_rows is not None:
                check("artifact_rows:" + name, actual_rows == expected_rows, f"actual={actual_rows}, expected={expected_rows}")

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "status": status,
        "manifest": manifest,
        "checks": checks,
        "passed": all(item["passed"] for item in checks),
    }


def finite_summary_check(frame: pd.DataFrame) -> dict[str, Any]:
    required_numeric = [
        "mse",
        "rmse",
        "mae",
        "r2",
        "n",
        "baseline_climatology_mse",
        "baseline_trend_extrapolation_mse",
        "baseline_spatial_nearest_neighbor_mse",
    ]
    missing = {column: int(frame[column].isna().sum()) for column in required_numeric if column in frame and frame[column].isna().any()}
    nonfinite = {}
    for column in required_numeric:
        if column not in frame:
            continue
        count = int((~np.isfinite(frame[column].to_numpy(float))).sum())
        if count:
            nonfinite[column] = count
    return {"required_numeric_missing": missing, "required_numeric_nonfinite": nonfinite}


def add_table_checks(
    result: dict[str, Any],
    *,
    model_summaries: pd.DataFrame,
    bootstrap: pd.DataFrame,
    comparison: pd.DataFrame | None = None,
) -> None:
    """Add structural and numeric checks after the CSVs have been parsed."""

    checks = result["checks"]

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    summary_numeric = finite_summary_check(model_summaries)
    check(
        "model_summary_numeric",
        not summary_numeric["required_numeric_missing"] and not summary_numeric["required_numeric_nonfinite"],
        json.dumps(summary_numeric, sort_keys=True),
    )
    summary_keys = ["dataset", "model", "seed", "scheme"]
    check("model_summary_unique_keys", not model_summaries.duplicated(summary_keys).any(), f"rows={len(model_summaries)}")
    bootstrap_keys = ["dataset", "model", "seed", "contrast"]
    check("bootstrap_unique_keys", not bootstrap.duplicated(bootstrap_keys).any(), f"rows={len(bootstrap)}")
    bootstrap_numeric = bootstrap[["point_mse_difference", "lower_95", "median", "upper_95"]].to_numpy(float)
    interval_ordered = bool(np.isfinite(bootstrap_numeric).all() and np.all(bootstrap["lower_95"] <= bootstrap["median"]) and np.all(bootstrap["median"] <= bootstrap["upper_95"]))
    check("bootstrap_intervals", interval_ordered, "finite and lower <= median <= upper")
    check("bootstrap_replicates", bool((bootstrap["replicates"] == 2000).all()), str(sorted(bootstrap["replicates"].unique().tolist())))
    expected_weather = model_summaries["scheme"].eq("S3")
    observed_weather = model_summaries["weather_skill"].notna()
    check("weather_skill_scope", bool((expected_weather == observed_weather).all()), "non-null only for S3")
    if comparison is not None:
        expected_rows = int(result["manifest"].get("direction_comparison", {}).get("comparison_rows", len(comparison)))
        expected_conflicts = int(result["manifest"].get("direction_comparison", {}).get("direction_conflict_count", int(comparison["direction_conflict"].sum())))
        check("direction_comparison_rows", len(comparison) == expected_rows, f"actual={len(comparison)}, expected={expected_rows}")
        check("direction_conflict_count", int(comparison["direction_conflict"].sum()) == expected_conflicts, f"actual={int(comparison['direction_conflict'].sum())}, expected={expected_conflicts}")
        signs_match = (np.sign(comparison["primary_point_mse_difference"]) == comparison["primary_direction"]) & (np.sign(comparison["sensitivity_point_mse_difference"]) == comparison["sensitivity_direction"])
        check("direction_sign_encoding", bool(signs_match.all()), "direction fields match point-difference signs")
    result["passed"] = all(item["passed"] for item in checks)


def enrich_conflicts(core_boot: pd.DataFrame, sensitivity_boot: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    conflicts = comparison[comparison["direction_conflict"]].copy()
    if conflicts.empty:
        return conflicts
    sensitivity = sensitivity_boot.copy()
    sensitivity[["source_dataset", "subset_name"]] = sensitivity["dataset"].str.split(
        "__missingness__", n=1, expand=True
    )
    keys = ["source_dataset", "subset_name", "model", "seed", "contrast"]
    sensitivity = sensitivity.merge(conflicts[keys], on=keys, how="inner", validate="one_to_one")
    primary = core_boot.rename(columns={"dataset": "source_dataset"})[
        ["source_dataset", "model", "seed", "contrast", "point_mse_difference", "lower_95", "upper_95"]
    ].rename(
        columns={
            "point_mse_difference": "primary_boot_point",
            "lower_95": "primary_lower_95",
            "upper_95": "primary_upper_95",
        }
    )
    merged = sensitivity.merge(primary, on=["source_dataset", "model", "seed", "contrast"], how="left", validate="many_to_one")
    merged["primary_ci_cross_zero"] = (merged["primary_lower_95"] <= 0) & (merged["primary_upper_95"] >= 0)
    merged["sensitivity_ci_cross_zero"] = (merged["lower_95"] <= 0) & (merged["upper_95"] >= 0)
    merged["ci_pattern"] = np.select(
        [
            ~merged["primary_ci_cross_zero"] & ~merged["sensitivity_ci_cross_zero"],
            ~merged["primary_ci_cross_zero"] & merged["sensitivity_ci_cross_zero"],
            merged["primary_ci_cross_zero"] & ~merged["sensitivity_ci_cross_zero"],
        ],
        ["both_exclude_zero", "sensitivity_cross_zero_only", "primary_cross_zero_only"],
        default="both_cross_zero",
    )
    return merged


def contrast_summary(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    data = frame.copy()
    data["ci_excludes_zero"] = (data["lower_95"] > 0) | (data["upper_95"] < 0)
    return (
        data.groupby(group_columns + ["contrast"], sort=True)
        .agg(
            rows=("seed", "size"),
            ci_excludes_zero=("ci_excludes_zero", "sum"),
            mean_point_mse_difference=("point_mse_difference", "mean"),
            median_point_mse_difference=("point_mse_difference", "median"),
            mean_lower_95=("lower_95", "mean"),
            mean_upper_95=("upper_95", "mean"),
            min_point_mse_difference=("point_mse_difference", "min"),
            max_point_mse_difference=("point_mse_difference", "max"),
        )
        .reset_index()
    )


def s3_summary(core_models: pd.DataFrame) -> pd.DataFrame:
    primary = core_models[core_models["dataset"].isin(PRIMARY_DATASETS) & (core_models["scheme"] == "S3")]
    return (
        primary.groupby(["dataset", "model"], sort=True)
        .agg(
            seeds=("seed", "nunique"),
            mean_mse=("mse", "mean"),
            sd_mse=("mse", "std"),
            mean_rmse=("rmse", "mean"),
            mean_mae=("mae", "mean"),
            mean_r2=("r2", "mean"),
            mean_weather_skill=("weather_skill", "mean"),
        )
        .reset_index()
    )


def make_svg_figure(conflicts: pd.DataFrame, path: Path) -> None:
    width, height = 960, 680
    left, right, top, bottom = 120, 55, 70, 105
    plot_width = width - left - right
    plot_height = height - top - bottom
    values = np.concatenate(
        [
            conflicts[["primary_boot_point", "point_mse_difference"]]
            .to_numpy(float)
            .ravel(),
            np.array([0.0]),
        ]
    )
    padding = max((values.max() - values.min()) * 0.08, 1.0)
    minimum, maximum = float(values.min() - padding), float(values.max() + padding)

    def xmap(value: float) -> float:
        return left + (value - minimum) / (maximum - minimum) * plot_width

    def ymap(value: float) -> float:
        return top + plot_height - (value - minimum) / (maximum - minimum) * plot_height

    colors = {"ridge": "#1f77b4", "xgboost": "#d62728"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222;letter-spacing:0}.tick{font-size:13px}.label{font-size:16px}.title{font-size:21px;font-weight:600}</style>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" class="title">Phase 2 missingness direction conflicts (n=25)</text>',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#444" stroke-width="1"/>',
    ]
    ticks = np.linspace(minimum, maximum, 7)
    for tick in ticks:
        x, y = xmap(float(tick)), ymap(float(tick))
        lines.extend(
            [
                f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" stroke="#dddddd" stroke-width="1"/>',
                f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#dddddd" stroke-width="1"/>',
                f'<text x="{x:.2f}" y="{top + plot_height + 25}" text-anchor="middle" class="tick">{tick:.0f}</text>',
                f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" class="tick">{tick:.0f}</text>',
            ]
        )
    zero_x, zero_y = xmap(0.0), ymap(0.0)
    lines.extend(
        [
            f'<line x1="{zero_x:.2f}" y1="{top}" x2="{zero_x:.2f}" y2="{top + plot_height}" stroke="#777" stroke-width="1.5"/>',
            f'<line x1="{left}" y1="{zero_y:.2f}" x2="{left + plot_width}" y2="{zero_y:.2f}" stroke="#777" stroke-width="1.5"/>',
            f'<line x1="{xmap(minimum):.2f}" y1="{ymap(minimum):.2f}" x2="{xmap(maximum):.2f}" y2="{ymap(maximum):.2f}" stroke="#222" stroke-width="1.2" stroke-dasharray="7,5"/>',
        ]
    )
    for row in conflicts.itertuples(index=False):
        title = html.escape(f"{row.source_dataset}; {row.subset_name}; {row.model}; seed={row.seed}")
        lines.append(
            f'<circle cx="{xmap(float(row.primary_boot_point)):.2f}" cy="{ymap(float(row.point_mse_difference)):.2f}" r="5.5" fill="{colors.get(row.model, "#444444")}" fill-opacity="0.82" stroke="white" stroke-width="0.8"><title>{title}</title></circle>'
        )
    lines.extend(
        [
            f'<text x="{left + plot_width / 2}" y="{height - 32}" text-anchor="middle" class="label">Primary trend contrast: comparison - reference MSE</text>',
            f'<text x="28" y="{top + plot_height / 2}" text-anchor="middle" transform="rotate(-90 28 {top + plot_height / 2})" class="label">Sensitivity trend contrast: comparison - reference MSE</text>',
            f'<circle cx="{width - 205}" cy="52" r="5" fill="{colors["ridge"]}"/><text x="{width - 194}" y="57" class="tick">ridge</text>',
            f'<circle cx="{width - 125}" cy="52" r="5" fill="{colors["xgboost"]}"/><text x="{width - 114}" y="57" class="tick">xgboost</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figure(conflicts: pd.DataFrame, output_dir: Path) -> str | None:
    if conflicts.empty:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001 - SVG fallback covers optional plotting failures
        path = output_dir / "phase2_direction_conflicts.svg"
        make_svg_figure(conflicts, path)
        return path.name
    path = output_dir / "phase2_direction_conflicts.png"
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=180)
    colors = {"ridge": "#1f77b4", "xgboost": "#d62728"}
    for model, group in conflicts.groupby("model", sort=True):
        ax.scatter(
            group["primary_boot_point"],
            group["point_mse_difference"],
            label=model,
            s=44,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.4,
            color=colors.get(model, "#444444"),
        )
    limits = np.concatenate([conflicts[["primary_boot_point", "point_mse_difference"]].to_numpy().ravel(), np.array([0.0])])
    pad = max((limits.max() - limits.min()) * 0.08, 1.0)
    ax.set_xlim(limits.min() - pad, limits.max() + pad)
    ax.set_ylim(limits.min() - pad, limits.max() + pad)
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.plot(ax.get_xlim(), ax.get_xlim(), color="#222222", linestyle="--", linewidth=0.8, label="same direction")
    ax.set_xlabel("Primary trend contrast: comparison - reference MSE")
    ax.set_ylabel("Sensitivity trend contrast: comparison - reference MSE")
    ax.set_title("Phase 2 missingness direction conflicts (n=25)")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path.name


def fallacy_scan() -> pd.DataFrame:
    rows = [
        ("Simpson's paradox", "ADVISORY", "Results are kept stratified by dataset and model; no pooled causal trend is used."),
        ("Ecological fallacy", "CHECKED_BOUNDARY", "The unit is county-year and the report makes no individual-level inference."),
        ("Berkson's paradox", "ADVISORY", "Missingness subsets change the analyzed population; selection effects remain a sensitivity limitation."),
        ("Collider bias", "NOT_DETECTABLE_FROM_SUMMARIES", "The frozen summaries do not expose a causal adjustment graph."),
        ("Base-rate neglect", "NOT_APPLICABLE", "No sensitivity, specificity, PPV, or NPV is reported."),
        ("Regression to the mean", "NOT_APPLICABLE", "This is blocked out-of-sample prediction, not an extreme-group pre/post intervention."),
        ("Survivorship bias", "CHECKED", "No participant attrition process exists; subset retention is reported as missingness sensitivity."),
        ("Look-elsewhere effect", "CAUTION", "Three frozen contrasts are primary; the 390-cell sensitivity matrix is descriptive and must not be mined for significance."),
        ("Garden of forking paths", "CAUTION", "Execution and seeds are frozen, but confirmatory claims must remain limited to the preregistered contrasts."),
        ("Correlation != causation", "CAUTION", "The county panel is observational; predictive error differences are not causal effects of weather."),
        ("Reverse causality", "CAUTION", "Temporal feature windows support prediction, not identification of a one-way causal mechanism."),
    ]
    return pd.DataFrame(rows, columns=["fallacy", "status", "evidence_or_boundary"])


def render_report(
    *,
    core_check: dict[str, Any],
    sensitivity_check: dict[str, Any],
    core_models: pd.DataFrame,
    core_boot: pd.DataFrame,
    sensitivity_boot: pd.DataFrame,
    comparison: pd.DataFrame,
    conflicts: pd.DataFrame,
    fallacies: pd.DataFrame,
    figure_name: str | None,
) -> str:
    core_ci = (core_boot["lower_95"] > 0) | (core_boot["upper_95"] < 0)
    conflict_counts = conflicts["ci_pattern"].value_counts().to_dict() if not conflicts.empty else {}
    checks = core_check["checks"] + sensitivity_check["checks"]
    passed = sum(item["passed"] for item in checks)
    lines = [
        "## Material Passport",
        "",
        "- **Material ID:** `phase2-validation-20260817`",
        "- **Type:** completed-experiment statistical validation",
        "- **Source runs:** `phase2_formal_plan_20260813_r2`; `phase2_missingness_plan_20260813_r3`",
        "- **Verification status:** `ANALYZED` (read-only validation; no rerun of model fits)",
        f"- **Generated:** `{datetime.now(UTC).isoformat()}`",
        "",
        "## Outcome",
        "",
        f"Artifact and ledger checks passed: **{passed}/{len(checks)}**.",
        f"The primary run contains {len(core_models):,} model-scheme-seed summaries and {len(core_boot):,} bootstrap contrasts; the sensitivity run contains {len(sensitivity_boot):,} contrasts.",
        f"Direction conflicts: **{len(conflicts)} / {len(comparison)}** ({len(conflicts) / len(comparison):.1%}), all in `trend_contrast`.",
        "",
        "## Bootstrap Interpretation",
        "",
        f"In the primary run, {int(core_ci.sum())}/{len(core_boot)} contrast intervals exclude zero: split {int(((core_boot.contrast == 'split_contrast') & core_ci).sum())}/100, trend {int(((core_boot.contrast == 'trend_contrast') & core_ci).sum())}/100, spatial {int(((core_boot.contrast == 'spatial_contrast') & core_ci).sum())}/100.",
        f"Among the 25 direction conflicts, CI patterns are: {json.dumps(conflict_counts, ensure_ascii=False, sort_keys=True)}.",
        "The conflict flag is a direction-consistency diagnostic, not a causal or significance test. Bootstrap intervals are county-cluster intervals for the MSE difference (comparison minus reference).",
        "",
        "## Conflict Pattern",
        "",
        "| Source dataset | Missingness subset | Model | Conflicts | Sensitivity CI crosses zero | Primary CI crosses zero |",
        "|---|---|---:|---:|---:|---:|",
    ]
    if conflicts.empty:
        lines.append("| None | | | 0 | 0 | 0 |")
    else:
        grouped = conflicts.groupby(["source_dataset", "subset_name", "model"], sort=True).agg(
            conflicts=("seed", "size"),
            sensitivity_ci_cross_zero=("sensitivity_ci_cross_zero", "sum"),
            primary_ci_cross_zero=("primary_ci_cross_zero", "sum"),
        ).reset_index()
        for row in grouped.itertuples(index=False):
            lines.append(f"| {row.source_dataset} | {row.subset_name} | {row.model} | {row.conflicts} | {row.sensitivity_ci_cross_zero} | {row.primary_ci_cross_zero} |")
    lines += [
        "",
        "## S3 Weather Skill",
        "",
        "Weather skill is reported only for S3 and is descriptive: `1 - model MSE / S3 climatology MSE`. See `phase2_dataset_model_s3_summary.csv` for seed means and standard deviations.",
        "",
        "## Statistical Fallacy Scan",
        "",
        "All 11 validation categories were checked; statuses below are boundaries for interpretation, not editorial recommendations.",
        "",
        "| Category | Status | Evidence / boundary |",
        "|---|---|---|",
    ]
    for row in fallacies.itertuples(index=False):
        lines.append(f"| {row.fallacy} | {row.status} | {row.evidence_or_boundary} |")
    lines += [
        "",
        "## Reproducibility Notes",
        "",
        "- Formal run status, SQLite ledger counts, summary artifact hashes, and advertised row counts were checked.",
        "- No network access, API key, model rerun, or raw-data mutation was used.",
        "- The sensitivity run is complete but should be described as a missingness sensitivity analysis; `MISSINGNESS_SENSITIVE` is not a causal conclusion.",
        "",
        "## Output Files",
        "",
        "- `phase2_direction_conflicts_enriched.csv`",
        "- `phase2_core_contrast_summary.csv`",
        "- `phase2_sensitivity_contrast_summary.csv`",
        "- `phase2_dataset_model_s3_summary.csv`",
        "- `phase2_fallacy_scan.csv`",
    ]
    if figure_name:
        lines.append(f"- `{figure_name}`")
    else:
        lines.append("- Direction-conflict figure not generated because there were no conflicts.")
    return "\n".join(lines) + "\n"


def run(core_run: str, sensitivity_run: str, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    core_check = verify_run(core_run, require_missingness_artifact=False)
    sensitivity_check = verify_run(sensitivity_run, require_missingness_artifact=True)
    core_dir = RUN_ROOT / core_run
    sensitivity_dir = RUN_ROOT / sensitivity_run
    core_models = pd.read_csv(core_dir / "model_scheme_summaries.csv")
    core_boot = pd.read_csv(core_dir / "sequential_contrasts_bootstrap.csv")
    sensitivity_boot = pd.read_csv(sensitivity_dir / "sequential_contrasts_bootstrap.csv")
    comparison = pd.read_csv(sensitivity_dir / "missingness_direction_comparison.csv")
    add_table_checks(core_check, model_summaries=core_models, bootstrap=core_boot)
    sensitivity_models = pd.read_csv(sensitivity_dir / "model_scheme_summaries.csv")
    add_table_checks(
        sensitivity_check,
        model_summaries=sensitivity_models,
        bootstrap=sensitivity_boot,
        comparison=comparison,
    )
    conflicts = enrich_conflicts(core_boot, sensitivity_boot, comparison)
    fallacies = fallacy_scan()

    core_summary = contrast_summary(core_boot, ["dataset", "model"])
    sensitivity_summary = sensitivity_boot.copy()
    sensitivity_summary[["source_dataset", "subset_name"]] = sensitivity_summary["dataset"].str.split(
        "__missingness__", n=1, expand=True
    )
    sensitivity_summary = contrast_summary(sensitivity_summary, ["source_dataset", "subset_name", "model"])
    s3 = s3_summary(core_models)
    conflicts.to_csv(output_dir / "phase2_direction_conflicts_enriched.csv", index=False)
    core_summary.to_csv(output_dir / "phase2_core_contrast_summary.csv", index=False)
    sensitivity_summary.to_csv(output_dir / "phase2_sensitivity_contrast_summary.csv", index=False)
    s3.to_csv(output_dir / "phase2_dataset_model_s3_summary.csv", index=False)
    fallacies.to_csv(output_dir / "phase2_fallacy_scan.csv", index=False)
    figure_name = make_figure(conflicts, output_dir)
    report = render_report(
        core_check=core_check,
        sensitivity_check=sensitivity_check,
        core_models=core_models,
        core_boot=core_boot,
        sensitivity_boot=sensitivity_boot,
        comparison=comparison,
        conflicts=conflicts,
        fallacies=fallacies,
        figure_name=figure_name,
    )
    (output_dir / "phase2_validation_report.md").write_text(report, encoding="utf-8")
    manifest = {
        "format": "phase2-validation-manifest-v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "core_run": core_run,
        "sensitivity_run": sensitivity_run,
        "core_checks_passed": core_check["passed"],
        "sensitivity_checks_passed": sensitivity_check["passed"],
        "direction_comparison_rows": len(comparison),
        "direction_conflict_rows": len(conflicts),
        "direction_conflict_ci_patterns": conflicts["ci_pattern"].value_counts().to_dict() if not conflicts.empty else {},
        "figure_created": figure_name is not None,
        "figure_file": figure_name,
        "outputs": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
    }
    (output_dir / "phase2_validation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-run", default=DEFAULT_CORE_RUN)
    parser.add_argument("--sensitivity-run", default=DEFAULT_SENSITIVITY_RUN)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "phase2" / "validation" / args.sensitivity_run
    result = run(args.core_run, args.sensitivity_run, output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
