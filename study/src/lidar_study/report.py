from __future__ import annotations

import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .geometry import perturbations, transform_points
from .storage import read_json, write_json


def result_table(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        row = {key: value for key, value in record.items() if not isinstance(value, dict | list)}
        row.update({f"fit_{key}": value for key, value in record.get("fit", {}).items()})
        for key, value in record.get("georeference_shift", {}).items():
            row[f"georeference_{key}"] = value
        coarse = record.get("coarse_result")
        if coarse:
            row["coarse_preprocessing_s"] = coarse["preprocessing_s"]
            for key in ("preprocessing_s", "model_load_s", "inference_s", "peak_gpu_memory_bytes"):
                if key in coarse["details"]:
                    row[f"learned_{key}"] = coarse["details"][key]
        row["reference_flags"] = ";".join(record.get("reference_flags", []))
        rows.append(row)
    table = pd.DataFrame(rows)
    for key in ("success_1m_5deg", "success_2m_10deg"):
        table[key] = table.get(key, pd.Series(False, index=table.index)).eq(True)
    return table


def summarize(table: pd.DataFrame, seed: int = 20261101) -> tuple[pd.DataFrame, pd.DataFrame]:
    trials = table[table.kind != "reference"].copy()
    location_rows = []
    for (method, location), group in trials.groupby(["method", "location"]):
        eligible = group[group.reference_reliable.eq(True)]
        location_rows.append(
            {
                "method": method,
                "location": location,
                "kind": group.kind.iloc[0],
                "attempts": len(group),
                "eligible_attempts": len(eligible),
                "algorithm_failures": int(group.status.eq("failed").sum()),
                "success_rate": eligible.success_1m_5deg.mean() if len(eligible) else np.nan,
                "sensitivity_success_rate": eligible.success_2m_10deg.mean()
                if len(eligible)
                else np.nan,
                "reference_overlap": group.reference_overlap.iloc[0],
                "mean_total_s": group.total_s.mean(),
            }
        )
    locations = pd.DataFrame(location_rows)
    summaries = []
    rng = np.random.default_rng(seed)
    for method, group in locations.groupby("method"):
        rates = group.success_rate.dropna().to_numpy()
        if len(rates) >= 2:
            samples = rng.choice(rates, (2000, len(rates)), replace=True).mean(axis=1)
            low, high = np.quantile(samples, [0.025, 0.975])
        else:
            low, high = np.nan, np.nan
        summaries.append(
            {
                "method": method,
                "locations": len(group),
                "eligible_locations": len(rates),
                "attempts": int(group.attempts.sum()),
                "eligible_attempts": int(group.eligible_attempts.sum()),
                "algorithm_failures": int(group.algorithm_failures.sum()),
                "location_mean_success": rates.mean() if len(rates) else np.nan,
                "bootstrap_95_low": low,
                "bootstrap_95_high": high,
                "sensitivity_success": group.sensitivity_success_rate.mean(),
                "mean_total_s": group.mean_total_s.mean(),
            }
        )
    return locations, pd.DataFrame(summaries)


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _pair_plot(source, target, path: Path, title: str):
    source = source[:: max(1, len(source) // 12000)]
    target = target[:: max(1, len(target) // 16000)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, dimensions, labels in zip(
        axes, [(0, 1), (0, 2)], [("X (m)", "Y (m)"), ("X (m)", "Z (m)")], strict=True
    ):
        axis.scatter(
            target[:, dimensions[0]], target[:, dimensions[1]], s=1, alpha=0.35, label="ALS"
        )
        axis.scatter(
            source[:, dimensions[0]], source[:, dimensions[1]], s=1, alpha=0.35, label="MLS"
        )
        axis.set(xlabel=labels[0], ylabel=labels[1], aspect="equal")
    axes[0].legend(markerscale=5)
    fig.suptitle(title)
    _save(fig, path)


def report(output: Path) -> Path:
    manifest = read_json(output / "pairs.json")
    records = [read_json(path) for path in sorted((output / "records").glob("*/*.json"))]
    if not records:
        raise ValueError("No registration records; run an experiment first")
    destination = output / "report"
    destination.mkdir(parents=True, exist_ok=True)
    table = result_table(records)
    table.to_csv(destination / "trials.csv", index=False)
    locations, summary = summarize(table, manifest["config"]["seed"])
    locations.to_csv(destination / "by_location.csv", index=False)
    summary.to_csv(destination / "by_method.csv", index=False)
    matched = locations.pivot(index="location", columns="method", values="success_rate")
    matched.to_csv(destination / "matched_locations.csv")
    references = table[table.kind == "reference"]
    references.to_csv(destination / "zero_perturbation.csv", index=False)
    trials = table[table.kind != "reference"]
    eligible = trials[trials.reference_reliable.eq(True)]
    images = []
    pairs = {pair["location"]: pair for pair in manifest["pairs"]}
    trajectory = pd.read_csv(output / "trajectory.csv")
    dataset = read_json(output / "dataset.json")
    fig, axis = plt.subplots(figsize=(8, 7))
    axis.plot(trajectory.x, trajectory.y, color="gray", linewidth=1, label="MLS trajectory")
    lo, hi = dataset["aerial_bounds_min"], dataset["aerial_bounds_max"]
    axis.plot(
        [lo[0], hi[0], hi[0], lo[0], lo[0]],
        [lo[1], lo[1], hi[1], hi[1], lo[1]],
        "--",
        label="ALS bbox",
    )
    for index, pair in enumerate(pairs.values()):
        origin = pair["crop_center"]
        axis.add_patch(plt.Circle(origin[:2], pair["crop_radius_m"], fill=False, alpha=0.2))
        axis.scatter(*origin[:2], s=20)
        axis.annotate(str(index), origin[:2])
    axis.set(
        xlabel="MLS ENU X (m)", ylabel="MLS ENU Y (m)", aspect="equal", title="Shared prior crops"
    )
    axis.legend()
    images.append("coverage.png")
    _save(fig, destination / images[-1])

    for method, group in eligible[eligible.kind == "local"].groupby("method"):
        # Average directions within each location/cell before averaging locations.
        by_cell = group.groupby(["location", "translation_m", "yaw_deg"]).success_1m_5deg.mean()
        heat = by_cell.groupby(["translation_m", "yaw_deg"]).mean().unstack()
        fig, axis = plt.subplots(figsize=(7, 5))
        image = axis.imshow(
            heat.to_numpy(), vmin=0, vmax=1, cmap="viridis", origin="lower", aspect="auto"
        )
        axis.set(
            xticks=range(len(heat.columns)),
            xticklabels=heat.columns,
            yticks=range(len(heat.index)),
            yticklabels=heat.index,
            xlabel="Yaw magnitude (deg)",
            ylabel="Translation magnitude (m)",
            title=method,
        )
        fig.colorbar(image, ax=axis, label="Location-weighted recovery")
        images.append(f"heatmap_{method}.png")
        _save(fig, destination / images[-1])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for method, group in locations.groupby("method"):
        axes[0].scatter(group.reference_overlap, group.success_rate, label=method, alpha=0.7)
        bins = pd.cut(group.reference_overlap, np.linspace(0, 1, 6), include_lowest=True)
        curve = group.groupby(bins, observed=True).agg(
            overlap=("reference_overlap", "mean"), recovery=("success_rate", "mean")
        )
        axes[0].plot(curve.overlap, curve.recovery, alpha=0.5)
    axes[0].set(
        xlabel="Reference overlap at 1 m", ylabel="Per-location recovery", ylim=(-0.05, 1.05)
    )
    axes[0].legend()
    axes[1].bar(summary.method, summary.mean_total_s)
    axes[1].set(
        ylabel="Mean cold pipeline time (s)", title="Includes shared preprocessing and model load"
    )
    axes[1].tick_params(axis="x", rotation=30)
    images.append("overlap_runtime.png")
    _save(fig, destination / images[-1])

    errors = ["x_error_m", "y_error_m", "z_error_m", "yaw_error_deg"]
    if all(key in eligible for key in errors):
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for axis, key in zip(axes, errors, strict=True):
            groups = [(name, group[key].dropna()) for name, group in eligible.groupby("method")]
            groups = [(name, values) for name, values in groups if len(values)]
            if groups:
                axis.boxplot(
                    [v for _, v in groups], tick_labels=[n for n, _ in groups], showfliers=False
                )
            axis.set(title=key)
            axis.tick_params(axis="x", rotation=45)
        images.append("axis_errors.png")
        _save(fig, destination / images[-1])
    for pair in list(pairs.values())[:3]:
        with np.load(output / pair["file"], allow_pickle=False) as points:
            images.append(f"{pair['location']}_georeferenced.png")
            _pair_plot(
                points["source"],
                points["target"],
                destination / images[-1],
                f"{pair['location']} georeferenced, "
                f"overlap={pair['reference_fit']['overlap_1m']:.3f}",
            )
    for method in trials.method.unique():
        method_rows = [
            row
            for row in records
            if row["method"] == method
            and row["kind"] != "reference"
            and row["status"] == "ok"
            and row["reference_reliable"]
        ]
        for success in (True, False):
            candidates = [row for row in method_rows if row.get("success_1m_5deg") == success]
            if not candidates:
                continue
            row = sorted(candidates, key=lambda r: r["translation_error_m"], reverse=not success)[0]
            with np.load(output / pairs[row["location"]]["file"], allow_pickle=False) as points:
                images.append(f"{method}_{'success' if success else 'failure'}.png")
                _pair_plot(
                    transform_points(points["source"], np.asarray(row["transform"])),
                    points["target"],
                    destination / images[-1],
                    f"{method}: {row['location']} {row['trial_id']} "
                    f"(translation {row['translation_error_m']:.2f} m, "
                    f"yaw {row['yaw_error_deg']:.2f} deg)",
                )
    expected_per_method = {
        method: len(pairs)
        for method in manifest["config"]["arms"]
        if method in ("fpfh", "geotransformer")
    }
    actual_global = trials[trials.kind == "global"].groupby("method").size().to_dict()
    cfg = manifest["config"]
    expected = set()
    local_methods = [name for name in cfg["arms"] if name in ("icp", "plane_icp", "gicp", "vgicp", "ndt")]
    reference_methods = set(local_methods)
    if expected_per_method:
        reference_methods.add("plane_icp")
    for pair in pairs.values():
        seed = int(
            np.random.SeedSequence([cfg["seed"], int(pair["middle_scan_id"])]).generate_state(1)[0]
        )
        trials_at_location = perturbations(
            cfg["translation_m"], cfg["yaw_deg"], cfg["directions"], seed
        )
        for method in reference_methods:
            expected.add((pair["location"], method, "reference"))
        for method in local_methods:
            expected.update((pair["location"], method, trial.id) for trial in trials_at_location)
        for method in expected_per_method:
            expected.add((pair["location"], method, "fixed_pair"))
    observed = {(row["location"], row["method"], row["trial_id"]) for row in records}
    missing_records = len(expected - observed)
    warnings = [
        "Recovery is relative to each refiner's T0, not surveyed absolute accuracy.",
        "Local rows are repeated trials; global arms run once per location and are never expanded.",
        "Local per-location rates and single global outcomes have different initialization tasks.",
        "Nearby submaps may share scene geometry. Location-bootstrap intervals are descriptive, "
        "not proof of independence.",
        "Algorithm failures count as failures; unreliable T0 locations are excluded, "
        "with denominators shown.",
        "Georeferenced source coordinates encode the shared prior. "
        "This is not city-wide place recognition.",
    ]
    if len(pairs) < 20:
        warnings.append(
            "PILOT ONLY: fewer than the proposal's 20-30 locations; no final generalization claim."
        )
    if any(actual_global.get(method, 0) != count for method, count in expected_per_method.items()):
        warnings.append("INCOMPLETE: missing global-arm records.")
    if missing_records:
        warnings.append(f"INCOMPLETE: {missing_records} expected experiment records are missing.")
    if "geotransformer" in cfg["arms"]:
        warnings.append(
            f"GeoTransformer is limited to {cfg['learned']['point_limit']} points/cloud on this "
            "GPU profile. Negative outcomes cannot separate domain shift from sparse sampling."
        )
    if table.status.eq("failed").any():
        warnings.append("Some algorithms failed; inspect error columns and learned worker logs.")
    write_json(
        destination / "summary.json",
        {
            "locations": len(pairs),
            "records": len(table),
            "warnings": warnings,
            "global_counts": actual_global,
            "expected_records": len(expected),
            "missing_records": missing_records,
            "reference_flagged": int((~references.reference_reliable).sum()),
        },
    )
    warning_html = "".join(f"<li>{html.escape(text)}</li>" for text in warnings)
    image_html = "".join(f'<figure><img src="{name}" alt="{name}"></figure>' for name in images)
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>MLS-to-ALS registration study</title>
<style>body{{max-width:1200px;margin:2em auto;font:16px system-ui;padding:1em}}
table{{border-collapse:collapse;font-size:13px}}th,td{{padding:6px;border:1px solid #ccc}}
img{{max-width:100%}}figure{{margin:2em 0}}.notice{{background:#fff5d6;padding:1em}}</style>
<h1>Ground-to-airborne LiDAR registration</h1>
<div class="notice"><ul>{warning_html}</ul></div>
<h2>Location-weighted results</h2>
{summary.to_html(index=False, float_format=lambda x: f"{x:.3f}")}
<h2>Matched locations</h2>{matched.to_html(float_format=lambda x: f"{x:.3f}")}
<p>CSV: <a href="trials.csv">all trials</a>, <a href="zero_perturbation.csv">T0 diagnostics</a>,
<a href="by_location.csv">location aggregates</a>,
<a href="by_method.csv">method aggregates</a>.</p>
{image_html}
<h2>Resolved configuration</h2><pre>{html.escape(str(manifest["config"]))}</pre>
</html>"""
    index = destination / "index.html"
    index.write_text(page)
    return index
