"""Portable scientific figures, tables and machine-readable provenance."""

from pathlib import Path
import hashlib, json, shutil, re
from latex_tables import longtable

SOURCES = {
    "distance": "local_trials + local_checks, zero yaw",
    "heading": "local_trials + local_checks, zero translation",
    "grid": "local_trials + local_checks, translation × yaw",
    "references": "local_checks and local_trials",
    "errors": "local_trials.translation_error_m",
    "yaw_cdf": "local_trials.yaw_error_deg (absolute)",
    "overlap": "local_trials.georef_overlap and local_checks.plane",
    "stopping": "local_checks.own and converged",
    "sites": "site_map",
    "crop": "site_map and crop radius",
    "quality": "reference_quality",
    "paired": "local_checks.plane, joined by scan and trial",
    "uncertainty": "local_checks.plane and local_trials.block",
    "decisions": "global_checks",
    "initializers": "before_after",
    "rescue": "local_checks and global_checks",
    "rescue_starts": "local_checks and global_checks, joined by scan",
    "examples": "failure_examples and global_checks",
    "shuffle": "shuffle",
    "cost": "global_checks.seconds",
    "local_cost": "local_trials.solver_s",
    "runtime_recovery": "local_trials.solver_s and local_checks.plane",
    "settings": "matched_sensitivity",
    "components": "component_times",
    "exclusion": "local_checks and global_checks, scan 02616 membership",
}
REFUNIT = {
    "distance": ("plane T0", "m, fraction"),
    "heading": ("plane T0", "degrees, fraction"),
    "grid": ("plane T0", "m, degrees, fraction"),
    "references": ("own T0, plane T0, G", "fraction, starts"),
    "errors": ("own T0", "m, cumulative fraction"),
    "yaw_cdf": ("own T0", "degrees, cumulative fraction"),
    "quality": ("T0 relative to G", "m, degrees"),
    "overlap": ("overlap at G, recovery at plane T0", "fraction"),
    "stopping": ("own T0 and solver flag", "fraction, starts"),
    "sites": ("G and rounded prior", "m"),
    "crop": ("G and rounded prior", "m"),
    "paired": ("plane T0", "starts"),
    "uncertainty": ("plane T0", "percentage points"),
    "decisions": ("plane T0", "pairs"),
    "initializers": ("plane T0 and G", "pairs"),
    "rescue": ("plane T0", "sites, fraction"),
    "rescue_starts": ("plane T0", "starts, fraction"),
    "examples": ("plane T0", "decision category"),
    "shuffle": ("plane T0", "paired sites"),
    "cost": ("timed decision", "seconds per eligible pair"),
    "components": ("timed pipeline stages", "seconds per scheduled pair"),
    "local_cost": ("timed alignment", "ms per start"),
    "runtime_recovery": ("plane T0", "ms per start, fraction"),
    "settings": ("own T0 in each setting", "percentage points, starts"),
    "exclusion": ("plane T0 and G", "sites, starts, pairs, fraction"),
}
TABLE_INFO = {
    "local_results": (
        "Local outcomes, errors and warm runtime",
        "local_trials, local_checks",
        "20 shared sites, 1,344 starts per method",
        "own T0, plane T0 and G as labeled",
        "counts, m, degrees, ms",
    ),
    "coarse_results": (
        "Coarse proposal and final decisions",
        "global_checks, before_after",
        "30 plane-eligible pairs per pipeline",
        "common plane T0",
        "pairs, seconds",
    ),
    "failed_start_rescue": (
        "Potential rescue by method and translation magnitude",
        "local_checks, global_checks",
        "20 shared sites, one fixed coarse result per pair",
        "common plane T0",
        "starts, fractions",
    ),
    "final_error_quantiles": (
        "Final error and residual quantiles",
        "local_trials",
        "shared primary starts by method",
        "own T0 or transformed source to target, per row",
        "m, degrees, fraction",
    ),
    "site_results": (
        "Scheduled site inventory, screens, rates and decisions",
        "local_trials, local_checks, global_checks, site_map, reference_quality",
        "all 32 primary sites",
        "plane T0 with own and plane reference screens",
        "m, counts, fraction, category",
    ),
    "site_reference_quality": (
        "Reference screening by site and method",
        "reference_quality",
        "32 sites × four methods",
        "T0 relative to G, overlap at T0",
        "m, degrees, fraction",
    ),
    "parameter_sensitivity": (
        "Matched changes in strict recovery",
        "matched_sensitivity",
        "eligible starts common to baseline and variant within method",
        "own T0 of each setting",
        "percentage, percentage points, counts",
    ),
    "geometry_outcomes": (
        "Selection and errors of geometric examples",
        "saved transforms and strict flags",
        "purposively selected examples",
        "common plane T0",
        "m, degrees, status",
    ),
}


def save_figure(f, folder, key):
    for ext in ("svg", "pdf", "png"):
        meta = (
            {"Date": None}
            if ext == "svg"
            else {"CreationDate": None, "ModDate": None}
            if ext == "pdf"
            else {}
        )
        f.savefig(folder / (key + "." + ext), dpi=300, metadata=meta)


TABLE_INFO.update(
    {
        "experiment_parameters": (
            "Experimental parameters",
            "frozen configuration and study code",
            "scheduled study",
            "as specified",
            "as specified",
        ),
        "pipeline_definitions": (
            "Coarse pipeline definitions",
            "archived pipeline code",
            "five coarse arms",
            "estimator definitions",
            "as specified",
        ),
        "reference_definitions": (
            "Reference construction",
            "local_grid and geometry routines",
            "primary local settings",
            "own T0, plane T0, G",
            "as specified",
        ),
        "sensitivity_design": (
            "Sensitivity design",
            "archived schedule and preparation",
            "eight scheduled locations",
            "own T0 of each setting",
            "as specified",
        ),
        "strict_relaxed": (
            "Strict and relaxed recovery",
            "local_trials",
            "1,344 starts per method",
            "own T0",
            "success counts",
        ),
    }
)


def export(out, indexed, titles, results, contexts, plot_data):
    asset = out / "report_assets"
    for d in ("tables", "figures", "point_cloud_examples", "captions"):
        (asset / d).mkdir(parents=True, exist_ok=True)
    items = []

    def register(paths, doc):
        for p in paths:
            items.append(
                dict(
                    file=str(p.relative_to(asset)),
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                    **doc,
                )
            )

    for key, c in indexed.items():
        geom = key.startswith("geometry_")
        dest = asset / ("point_cloud_examples" if geom else "figures")
        files = []
        for ext in ["pdf", "svg", "png"]:
            p = dest / f"{key}.{ext}"
            shutil.copyfile(out / "figures" / p.name, p)
            files.append(p)
        p = dest / (key + ".csv")
        plot_data.get(key, c["frame"]).to_csv(p, index=False)
        files.append(p)
        reference, units = REFUNIT.get(
            key, ("common plane T0", "projected coordinates in m")
        )
        caption = c["caption"] + " " + c["body"]
        p = asset / "captions" / (key + ".md")
        p.write_text(f"# {titles[key]}\n\n{caption}\n\n{contexts[key]}\n")
        files.append(p)
        register(
            files,
            dict(
                purpose=titles[key],
                source=SOURCES.get(
                    key, "archived primary pair and endpoint matrices, selection.json"
                ),
                sample=contexts[key],
                reference=reference,
                units=units,
                settings="November 25 Munich protocol. " + c["caption"],
            ),
        )
    for k, b in results.items():
        folder = asset / "tables"
        csv = folder / (k + ".csv")
        b.to_csv(csv, index=False)
        purpose, source, sample, reference, units = TABLE_INFO[k]
        md = [
            "| " + " | ".join(map(str, b.columns)) + " |",
            "|" + "---|" * len(b.columns),
        ]
        for row in b.fillna("").itertuples(index=False, name=None):
            cells = [f"{x:.5g}" if isinstance(x, float) else str(x) for x in row]
            md.append("| " + " | ".join(s.replace("|", r"\|") for s in cells) + " |")
        tex = folder / (k + ".tex")
        tex.write_text(longtable(b, purpose))
        markdown = folder / (k + ".md")
        markdown.write_text("\n".join(md) + "\n")
        purpose, source, sample, reference, units = TABLE_INFO[k]
        register(
            [csv, tex, markdown],
            dict(
                purpose=purpose,
                source=source,
                sample=sample,
                reference=reference,
                units=units,
                settings="Primary; parameter_sensitivity uses the named matched variant."
                if k == "parameter_sensitivity"
                else "Primary setting.",
            ),
        )
    selection = asset / "point_cloud_examples" / "selection.json"
    if selection.exists():
        register(
            [selection],
            dict(
                purpose="Case selection and saved poses",
                source="Prepared archive",
                sample="Selected cases",
                reference="Common plane T0",
                units="meters, degrees, SE(3) matrices",
                settings="Primary",
            ),
        )
    (asset / "manifest.json").write_text(
        json.dumps({"study": "Munich four-method study", "files": items}, indent=2)
        + "\n"
    )
