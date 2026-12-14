"""English course report assembled from the validated Munich result frames."""

import base64
import html
import io
import json
import zipfile
import gzip
import re
from result_material import prepare, new_plots, ecdf
from geometry_examples import collect, draw, validate_examples
from asset_export import export, save_figure
from results_sections import render_tables
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from course_methods import PARAMETERS, PIPELINES, SENSITIVITY, crop_figure

ROOT = Path(__file__).resolve().parent
TITLE = "Initial-Pose Sensitivity in Classical and Learned Ground-to-Airborne LiDAR Registration"
SECTIONS = [
    ("overview", "A", "Research overview"),
    ("setup", "B", "Experimental setup"),
    ("local", "C", "Local registration"),
    ("coarse", "D", "Classical and learned coarse registration"),
    ("runtime", "E", "Runtime and computational cost"),
    ("sensitivity", "F", "Parameter sensitivity"),
    ("discussion", "G", "Discussion and conclusions"),
    ("appendix", "H", "Supplementary results and appendices"),
]
LABELS = {
    "icp": "Point ICP",
    "plane_icp": "Plane ICP",
    "gicp": "GICP",
    "vgicp": "VGICP",
    "geo": "GeoTransformer native",
    "fpfh": "FPFH native",
    "geo_plus": "GeoTransformer Plus",
    "fpfh_plus": "FPFH Plus",
    "normalized_native": "Normalized native",
}
TITLES = dict(
    geometry_sequence="Ground and airborne geometry through registration",
    geometry_method_contrast="Different endpoints on one prepared pair",
    geometry_converged_miss="Point ICP converged to an incorrect pose",
    yaw_cdf="Distribution of final absolute yaw error",
    runtime_recovery="Local recovery versus solver time",
    rescue_starts="Potential rescue of failed local starts",
    distance="Recovery under horizontal displacement",
    heading="Recovery under yaw error",
    grid="Joint sensitivity to translation and yaw",
    references="Local recovery under three references",
    errors="Distribution of final translation error",
    overlap="Initial overlap and recovery by location",
    decisions="Accepted, rejected and inaccurate coarse poses",
    initializers="Proposal and final pose recovery",
    local_cost="Time per local solver call",
    cost="Time per coarse decision",
    components="Preparation, descriptor and solver time",
    settings="Change in recovery under one parameter change",
    rescue="Coarse recovery at sites with a local miss",
    sites="Scan positions and crop centers",
    stopping="Registration Recovery vs. Solver Convergence",
    quality="Which reference poses passed screening?",
    paired="Shared and method-specific recoveries",
    uncertainty="Uncertainty in paired recovery differences",
    shuffle="Effect of permuting learned matches",
    exclusion="Sensitivity to calibration scan 02616",
    examples="Examples of coarse decisions",
    crop="From the trajectory prior to a registration start",
)


def escape(value):
    return html.escape(str(value))


def para(value):
    return "<p>" + escape(value) + "</p>"


def uri(kind, data):
    return f"data:{kind};base64," + base64.b64encode(data).decode()


def table(frame, numbered=True):
    return (
        '<div class="scroll" tabindex="0">'
        + frame.to_html(
            index=False, border=0, na_rep="—", float_format=lambda x: f"{x:.3g}"
        ).replace(
            "<thead>",
            ("<caption>Table @@TABLE@@</caption>" if numbered else "") + "<thead>",
            1,
        )
        + "</div>"
    )


def download(name, kind, data, label):
    return f'<a download="{escape(name)}" href="{uri(kind, data)}">{escape(label)}</a>'


def disclosure(title, body, opened=False):
    return f'<details class="extra" {"open" if opened else ""}><summary>{escape(title)}</summary>{body}</details>'


def html_section(key, content):
    _, letter, title = next(s for s in SECTIONS if s[0] == key)
    return f'<section class="chapter" id="{key}"><h2><small>{letter}</small>{title}</h2>{content}</section>'


def matrix(cols, rows):
    return table(pd.DataFrame(rows, columns=cols))


def publish(cfg, out, chapters, counts, sites, n, geometry_root=None):
    t = out / "tables"
    indexed = {c["key"]: c for c in chapters}
    frames = {k: c["frame"] for k, c in indexed.items()}
    ref = frames["references"].set_index("method")
    dec = frames["decisions"].set_index("method")
    scans = counts["sites"]
    eligible = int(dec.n.iloc[0])
    assert dec.n.eq(eligible).all()
    evidence = cfg["findings"]
    rescue = frames["rescue"].query("local=='plane_icp'").set_index("initializer")
    voxel = (
        frames["settings"]
        .query("method=='vgicp' and stage=='Sampling voxel · 1 m'")
        .iloc[0]
    )
    dist = frames["distance"].query("method=='plane_icp'").set_index("translation")
    first = frames["initializers"].set_index("method")
    ci = frames["uncertainty"].set_index("pair").loc["Plane ICP − GICP"]
    f, crop, scan = crop_figure(out)
    f.suptitle(f"Fixed target crop and example initial pose · site {scan}", fontsize=14)
    save_figure(f, out / "figures", "crop")
    plt.close(f)
    crop.to_csv(t / "report_crop.csv", index=False)
    indexed["crop"] = dict(
        frame=crop,
        body=f"The circle marks the boundary of the horizontal crop. The scan and prior positions are from site {scan}. The orange marker illustrates a 20 m offset and a yaw change. Its direction is schematic.",
        caption="The target crop is fixed while the registration start varies.",
    )

    h, g, results = prepare(t, LABELS)
    results["parameter_sensitivity"] = frames["settings"].copy()
    table_html = render_tables(results, LABELS, table)
    contexts = {}
    plot_data = {
        "errors": ecdf(h, "translation_error_m").rename(
            columns={"value": "translation_error_m"}
        )
    }

    def register(key, f, data, body, caption):
        save_figure(f, out / "figures", key)
        plt.close(f)
        data.to_csv(t / ("report_" + key + ".csv"), index=False)
        indexed[key] = dict(frame=data, body=body, caption=caption)

    for key, f, data, body in new_plots(h, results, LABELS):
        f.suptitle(TITLES[key], fontsize=14)
        caption = {
            "yaw_cdf": "Own-reference absolute yaw · all shared nonzero starts",
            "runtime_recovery": "Common plane reference · median elapsed alignment time",
            "rescue_starts": "Fraction of local misses at coarse-success sites · common plane reference",
        }[key]
        register(key, f, data, body, caption)
    pack_path = ROOT.parent / "published/course/geometry-private.json.gz"
    packs = []
    if geometry_root:
        packs = collect(geometry_root, h, g)
    elif pack_path.exists():
        packs = json.loads(gzip.decompress(pack_path.read_bytes()))
    if packs:
        validate_examples(packs, h, g)
    selection = []
    geom_metrics = []
    for pack in packs:
        key = pack["key"]
        f, points = draw(pack)
        plot_data[key] = points
        metrics = pd.DataFrame(pack["metrics"])
        geom_metrics.append(metrics)
        register(
            key,
            f,
            metrics,
            pack["rule"],
            f"Scan {pack['scan']} · initial offset of {pack['translation']:g} m and {pack['yaw']:g}° for local methods · final translation and absolute yaw errors are measured against plane T0.",
        )
        selection.append(
            {k: v for k, v in pack.items() if k not in ("source", "target")}
        )
    if packs:
        geo_dir = out / "report_assets/point_cloud_examples"
        geo_dir.mkdir(parents=True, exist_ok=True)
        (geo_dir / "selection.json").write_text(json.dumps(selection, indent=2))
        results["geometry_outcomes"] = pd.concat(geom_metrics, ignore_index=True)

    def geometry(key):
        pack = next(p for p in packs if p["key"] == key)
        metrics = indexed[key]["frame"][
            [
                "method",
                "start",
                "start_error_m",
                "start_abs_yaw_deg",
                "final_error_m",
                "final_abs_yaw_deg",
                "strict_plane",
                "converged",
            ]
        ].copy()
        metrics["converged"] = (
            metrics["converged"].map({True: "Yes", False: "No"}).fillna("—")
        )
        metrics.columns = [
            "Method",
            "Start",
            "Start Δt (m)",
            "Start |yaw| (°)",
            "Final Δt (m)",
            "Final |yaw| (°)",
            "Recovered",
            "Solver flag",
        ]
        return fig(
            key,
            context=f"One selected pair · {len(pack['source']):,} MLS and {len(pack['target']):,} ALS points sampled with a fixed random seed. Each view uses the same axes and scale across panels.",
        ) + table(metrics)

    def fig(key, extra="", context=""):
        c = indexed[key]
        data = c["frame"]
        display = data.head(100).replace(
            {"method": LABELS, "local": LABELS, "initializer": LABELS}
        )
        details = disclosure(
            f"Data table · {len(data):,} {'row' if len(data) == 1 else 'rows'}"
            + (" (first 100 displayed)" if len(data) > 100 else ""),
            table(display, False)
            + download(
                key + ".csv",
                "text/csv",
                data.to_csv(index=False).encode(),
                "Download CSV",
            ),
        )
        img = (
            uri("image/png", (out / "figures" / (key + ".png")).read_bytes())
            if key.startswith("geometry_")
            else uri("image/svg+xml", (out / "figures" / (key + ".svg")).read_bytes())
        )
        if not context:
            context = f"{sites} shared sites · {n:,} nonzero starts per method · primary setting"
        contexts[key] = context
        return f'<div class="result" id="{key}"><div class="copy"><h3>{TITLES[key]}</h3>{para(c["body"])}{para(extra) if extra else ""}{details}</div><figure><img src="{img}" alt="{escape(TITLES[key])}"><figcaption><b>Figure @@FIG@@.</b> {escape(c["caption"])}<br>{escape(context)}</figcaption></figure></div>'

    def story(keys):
        return (
            '<article class="story"><aside aria-hidden="true"></aside><div class="steps">'
            + "".join(keys)
            + "</div></article>"
        )

    def subsection(title, body):
        return "<h3>" + escape(title) + "</h3>" + body

    main = []
    main.append(
        html_section(
            "overview",
            f'<div class="facts"><div><b>{scans}</b>scan times</div><div><b>{sites}</b>shared local sites</div><div><b>{n:,}</b>starts per method</div><div><b>{eligible}</b>eligible coarse pairs</div></div>'
            + para(
                "How much initial error in position or heading can a local solver tolerate? Can a classical or learned coarse estimator provide a useful starting pose? Ground scanners capture building facades and street-level surfaces. Airborne LiDAR samples roofs and terrain from above. The two views share only part of the scene."
            )
            + para(
                f"The archive contains {counts['total_trials']:,} local method–start evaluations across all settings. The primary grid contributes {counts['primary_trials']:,} evaluations at {scans} sites. Screening all four reference poses yields {4 * n:,} primary evaluations on identical starts. Each coarse pipeline contributes one decision per eligible scan and crop."
            )
            + para(
                "Strict recovery requires a 3D translation error below 1 m and absolute yaw error below 5° relative to the named reference. Plane ICP and GICP recovered about half the shared starts. The two multi-proposal coarse pipelines each recovered seven of thirty eligible pairs."
            ),
        )
    )
    setup = subsection(
        "Ground scans, map and crop",
        para(
            "TUM-MLS-2016 provides two simultaneous ground scans per Munich site. Preprocessing retains finite returns within 60 m of each scanner, expresses both scans in the frame of scanner 1, applies a fixed leveling rotation estimated at earlier sites, and combines the scans. The airborne target is the aligned Bavarian ALS mosaic."
        )
        + para(
            "The selector uses trajectory metadata. It removes documented prior uses, keeps historically eligible survey labels with at least 50 preceding frames and greedily maximizes distance to known and already selected sites. Each site contributes two scans taken at the same instant. The earlier survey had already scored every scan from scanner 1."
        )
        + para(
            "The crop is a horizontal disk with an 80 m radius. Its center is the trajectory position from 50 frames earlier, rounded to the nearest 10 m on each horizontal axis. The target frame uses the median target elevation. Downsample both clouds to voxel centroids and use seeded sampling to enforce the same point limit on each cloud. The same arrays are reused across starting poses and methods."
        ),
    )
    setup += fig(
        "crop",
        context="One site · horizontal map coordinates relative to the supplied scan position",
    )
    setup += subsection(
        "Initialization and comparison poses",
        para(
            "G is the supplied scanner-to-map georeference in the prepared crop frame. For each grid cell, translate G horizontally and rotate about the vertical axis through its translation. The seed determines three horizontal directions and yaw signs for each site. Identical transforms count once. The unperturbed run defines a reference and contributes no recovery trial."
        )
        + matrix(
            ["Reference", "Construction", "Meaning"],
            [
                (
                    "Own T0",
                    "Run the same solver from G",
                    "Return to that solver’s zero-start endpoint measures repeatability.",
                ),
                (
                    "Common plane T0",
                    "Run point-to-plane ICP from G once per site and setting",
                    "All methods use the same endpoint. It can favor plane ICP.",
                ),
                (
                    "Supplied G",
                    "Use the dataset alignment directly",
                    "Agreement with supplied georeferencing. Independent survey accuracy is unknown.",
                ),
            ],
        )
        + para(
            "Consider a one-dimensional translation with zero yaw error. Suppose the method’s own T0 is at 0.0 m, plane T0 is at 1.4 m and the estimate is at 0.2 m. The estimate meets the translation threshold against its own T0 (0.2 m away) and exceeds it against plane T0 (1.2 m away). These coordinates illustrate the rule."
        ),
    )
    setup += subsection(
        "Parameters and reference eligibility",
        matrix(["Parameter", "Unit", "Baseline", "Variant", "Meaning"], PARAMETERS)
        + para(
            f"The relative pose is inverse(reference) × estimate. The protocol uses the full rotation angle for screening and absolute yaw for strict recovery. All four local T0s must pass at a site ({sites}/{scans}). Coarse evaluation requires only the plane T0 ({eligible}/{scans}). Conditioning on stable references may select easier scenes. Overlap serves three purposes. At G it describes the input, at T0 it helps screen the reference, and at the returned pose it measures the final fit."
        ),
    )
    setup += para(
        "At each site the signed increments are generated from a fixed seed plus the numeric scan ID. The perturbation rotates about G’s translation, so a pure yaw error cannot move the sensor origin."
    )
    setup += (
        geometry("geometry_sequence")
        if packs
        else para(
            "Real-cloud panels require the authorized prepared pairs or the private selected-case bundle."
        )
    )
    main.append(html_section("setup", setup))
    heading = frames["heading"]
    p = heading[(heading.method == "plane_icp")].sort_values("yaw")
    local = [
        fig(
            "distance",
            f"With a 5 m offset, plane ICP recovered {int(dist.loc[5, 'sum'])}/{int(dist.loc[5, 'size'])} starts. At 10 m this fell to {int(dist.loc[10, 'sum'])}/{int(dist.loc[10, 'size'])}.",
        ),
        fig(
            "heading",
            f"Plane ICP recovered {int(p.iloc[0]['sum'])}/{int(p.iloc[0]['size'])} starts at {p.iloc[0].yaw:g}° and {int(p.iloc[-1]['sum'])}/{int(p.iloc[-1]['size'])} at {p.iloc[-1].yaw:g}°.",
        ),
        fig(
            "grid",
            "Compare a cell across methods to hold both perturbations fixed. Large offsets sharply reduce recovery, even with the same map crop.",
        ),
        fig(
            "references",
            f"Plane ICP recovered {int(ref.loc['plane_icp', 'plane'])} starts and GICP recovered {int(ref.loc['gicp', 'plane'])} against plane T0. Appendix H gives their paired difference and block interval.",
        ),
        fig(
            "errors",
            "The steep early rise for GICP and plane ICP accompanies a long tail. A low median can coexist with large failures.",
        ),
        fig("yaw_cdf"),
        fig(
            "overlap",
            "Compare the vertical spread at similar initial overlap. Geometry and repeated starts vary by site, so this association alone cannot establish an overlap effect.",
        ),
    ]
    main.append(
        html_section(
            "local",
            para(
                "The four optimizers reuse identical prepared arrays and starting matrices. Point ICP minimizes point distances, plane ICP projects residuals onto target normals, GICP uses local covariances, and VGICP matches against voxel distributions. Appendix H distinguishes solver stopping from recovery."
            )
            + table_html["local"]
            + story(local),
        )
    )
    pipelines = para(
        "Each pipeline uses the same fixed scan and target at a given site. GeoTransformer uses pretrained KITTI weights in zero-shot inference with chunked attention and bounded neighborhoods. Native denotes the model’s own pose estimator. Plus denotes a separate proposal solver using the selected correspondences."
    )
    pipelines += matrix(
        [
            "Pipeline",
            "Descriptors and matches",
            "Pose estimator",
            "Refinement",
            "Decision",
            "Compute",
        ],
        PIPELINES,
    )
    pipelines += para(
        "FPFH native uses normal and feature radii of 1 and 2.5 m, a 1 m RANSAC correspondence threshold and an edge-length ratio of 0.9. Both native estimators return at most one hypothesis for final refinement. The two native baselines share exactly the same CPU point-to-plane ICP refiner. Native RANSAC and LGR estimate a full rigid pose. Leveling and the normalized source heading use the known vertical. Only the Plus proposal solver constrains rotation to yaw, followed by full rigid plane ICP refinement."
    )
    pipelines += para(
        "Both Plus paths draw 32,768 pairs, half uniformly and half by score, verify on up to 4,096 matches and keep up to 128 distinct modes. Each refined 32 candidates per eligible site. Rank refined poses by capped geometric error. Merge modes within 1 m at the transformed centroid and 5° of rotation. With multiple distinct modes, accept if the second-best score exceeds the best by at least 10% relative to the best."
    )
    coarse_ctx = f"{eligible} sites · one fixed pair per method · primary setting"
    main.append(
        html_section(
            "coarse",
            pipelines
            + subsection(
                "Coarse decisions on eligible pairs",
                para(
                    "Proposal and final columns count strict successes against plane T0. Runtime is the median of the per-pair totals for descriptor computation and pose estimation."
                )
                + table_html["coarse"],
            )
            + para(
                f"Among the {int(rescue.loc['fpfh_plus', 'sites_with_a_miss'])} shared sites with at least one plane ICP miss, FPFH Plus recovered {int(rescue.loc['fpfh_plus', 'recovered'])} and GeoTransformer Plus recovered {int(rescue.loc['geo_plus', 'recovered'])}. Appendix H gives the conditional counts."
            )
            + story(
                [
                    fig("decisions", context=coarse_ctx),
                    fig(
                        "initializers",
                        f"From the first proposal to the final decision, the FPFH Plus recovery count rose from {int(first.loc['fpfh_plus', 'first_plane'])} to {int(first.loc['fpfh_plus', 'final_plane'])} sites. The GeoTransformer Plus count rose from {int(first.loc['geo_plus', 'first_plane'])} to {int(first.loc['geo_plus', 'final_plane'])}. The proposal column scores the unrefined native pose or the highest-ranked Plus candidate. The final column includes refinement, candidate selection and rejection. The difference does not isolate the effect of an individual ICP call.",
                        coarse_ctx,
                    ),
                ]
            )
            + fig(
                "rescue_starts",
                "Each coarse path ran once per fixed pair. Assign that decision to every local miss at its site. The combined rate assumes perfect detection of local failure and gives a theoretical upper bound. Repeated assignments share the same coarse observation.",
                context=f"{sites} common sites · {n:,} local starts per method · one stored decision per pipeline and site",
            )
            + disclosure(
                "Counts and combined recovery upper bounds", table_html["rescue"]
            ),
        )
    )
    main.append(
        html_section(
            "runtime",
            para(
                "The workstation used an Intel Core Ultra 7 265 and an NVIDIA GeForce RTX 5060. Concurrent jobs can affect wall time. Local alignment used one thread per solver. Model loading and pair preparation are recorded separately where available."
            )
            + fig("runtime_recovery")
            + fig(
                "local_cost",
                "VGICP had the shortest median solver time and recovered the fewest shared starts.",
            )
            + fig(
                "cost",
                "The two Plus pipelines spent more time per decision and each recovered seven pairs. The recorded peak describes allocation during inference.",
                coarse_ctx,
            )
            + disclosure(
                "Runtime components and warm-map cost",
                fig(
                    "components",
                    context=f"All {scans} scheduled sites · warm-map component medians in seconds",
                ),
            ),
        )
    )
    main.append(
        html_section(
            "sensitivity",
            matrix(
                ["Changed factor", "Baseline → variant", "Affected computation"],
                SENSITIVITY,
            )
            + para(
                "The sensitivity analysis used every fourth site in the frozen ranking, starting with the first. Each experiment changes one configured factor and reruns the affected steps, including its reference. The comparison keeps scan/start keys eligible in both conditions for that method. The denominators in the data table therefore differ across contrasts."
            )
            + fig(
                "settings",
                f"VGICP gained {int(voxel.variant - voxel.primary)} net recoveries on {int(voxel.n)} paired starts with 1 m sampling and had zero net change at either correspondence gate. A change from 40% to 50% equals +10 percentage points. The sensitivity table gives rates, site and start counts, gains and losses. A change on this subset cannot be added to the full-sample rate.",
                f"Eight scheduled sites · {frames['settings'].n.min()}–{frames['settings'].n.max()} paired starts per reported contrast",
            )
            + subsection("Matched sensitivity counts", table_html["sensitivity"]),
        )
    )
    main.append(
        html_section(
            "discussion",
            para(evidence)
            + para(
                "With yaw held fixed, plane ICP and GICP retained a wider observed capture range than point ICP and VGICP. Increasing yaw also reduced recovery. The shared-reference comparison measures agreement with an estimated endpoint. The block-bootstrap interval for the difference between plane ICP and GICP includes zero."
            )
            + para(
                "The native FPFH and KITTI GeoTransformer pipelines produced no strict final recoveries on this cohort. Both Plus pipelines improved final recovery at greater computational cost. Their equal recovery counts and only partial overlap in successful sites leave the contribution of the learned descriptors unresolved."
            )
            + para(cfg["limits"])
            + para(
                "The experiment uses an available crop and an earlier trajectory prior. It evaluates this acquisition geometry and the tested zero-shot model. Absolute positioning error and transfer to independent routes require additional evidence."
            ),
        )
    )
    supp = [
        (
            "Site selection and historical survey split",
            fig(
                "sites",
                "The earlier single-scanner survey labeled 29 sites “embargo” and three “test.” That survey reserved the test sites for evaluation and used the embargo sites as buffers near partition boundaries. The present study sampled from both groups, so these historical labels do not define an independent test set here.",
                f"All {scans} selected scan times",
            ),
        ),
        (
            "Reference screening by site",
            fig("quality", context=f"Four T0 poses at each of {scans} scheduled sites"),
        ),
        (
            "Paired outcomes and sampling uncertainty",
            fig(
                "paired",
                "An oracle that always picks a successful method would recover the union. Its count is a theoretical upper bound.",
            )
            + fig(
                "uncertainty",
                f"The plane ICP minus GICP difference was {ci.difference_pp:.2f} percentage points (interval {ci.low:.2f} to {ci.high:.2f}). Blocks are 80 m squares indexed by floor(east/80) and floor(north/80). Starts at a site reuse the same geometry. Each draw resamples six blocks with replacement and carries every paired outcome along. The dot is the first method’s rate minus the second’s. The interval contains the 2.5th to 97.5th percentiles of 4,000 such differences. Crossing zero leaves the direction uncertain. Resampling uses recorded decisions.",
            ),
        ),
        (
            "Solver stopping and relaxed recovery",
            fig(
                "stopping",
                "All four small_gicp methods share the increment test in the parameter table. Hitting the 50-iteration budget can return a useful pose without setting the flag.",
            )
            + subsection(
                "Changing the evaluation tolerance",
                table(
                    ref[["own", "relaxed", "n"]]
                    .rename(
                        index=LABELS,
                        columns={
                            "own": "Strict <1 m / 5°",
                            "relaxed": "Relaxed <2 m / 10°",
                            "n": "Starts",
                        },
                    )
                    .rename_axis("Method")
                    .reset_index()
                ),
            ),
        ),
        (
            "Potential rescue and individual cases",
            fig(
                "rescue",
                context="Sites with ≥1 local miss · one coarse decision per site",
            )
            + fig("examples", context="Selected sites · primary decisions"),
        ),
        (
            "Correspondence shuffle control",
            fig(
                "shuffle",
                context=f"{len(frames['shuffle'])} paired sites · single target permutation · frozen proposal budget",
            ),
        ),
        (
            "Excluding the shared calibration scan",
            fig(
                "exclusion",
                "Scan 02616 contributed to the historical elevation alignment. Remove its stored outcomes and recompute the fractions. Both evaluations use the same calibrated map. An independently recalibrated map would be a different comparison.",
                "Local denominator counts starts · coarse denominator counts pairs",
            ),
        ),
    ]
    supp.append(
        (
            "Reproduction, provenance and measurement limits",
            para(
                "Use reporting/build.py with the frozen Munich tables. Each plotted outcome joins by setting, scan ID, method and trial. The output includes source tables, per-figure CSV files and SHA-256 checksums. The raw archive separately retains poses and scan/map hashes. Full pose replay requires authorized access to it."
            )
            + para(
                "Protocol sources include configs/settings.json, select_sites.py, prepare.py, local_grid.py, registration.py, global_runs.py, consensus.py and reliability.py. Bootstrap code is in reporting/more.py. The local convergence test comes from small_gicp 1.0.0 TerminationCriteria. GeoTransformer uses KITTI weights, attention chunks of 64 and five neighborhood limits of 64."
            )
            + para(
                "The course proposal’s local perturbation and native coarse-plus-plane comparisons are covered. Gravity-assisted Plus and normalization are supplementary configurations. Repeated sites and existing altitude calibration limit independence. Peak GPU allocation describes the measured forward pass. Isolated end-to-end utilization and independent ground truth are unavailable."
            ),
        )
    )
    supp.extend(
        [
            (
                "Final error and fit quantiles",
                para(
                    "Each row summarizes 1,344 primary starts. Components and Euler angles are signed in the own-reference frame. Absolute yaw is unsigned. RMSE and overlap use the final transformed MLS points and their closest ALS neighbors."
                )
                + table_html["quant"],
            ),
            (
                "Site-level inventory",
                para(
                    "All 32 primary sites. The “Starts per method” column counts distinct nonzero starts. Cells give own-reference eligibility and strict recovery rate against the plane reference where both references pass. The shared column identifies the main cohort."
                )
                + table_html["locations"]
                + subsection("Coarse decision per fixed pair", table_html["decisions"])
                + subsection(
                    "Reference quality by method",
                    para(
                        "Entries give shift from G (m), full rotation from G (degrees), and directional overlap at T0. Flags are included in the site_reference_quality CSV."
                    )
                    + table_html["quality"],
                ),
            ),
        ]
    )
    if packs:
        supp.append(
            (
                "Saved examples of success and failure",
                para(
                    "These examples illustrate particular outcomes. The coarse rows describe the first stored proposal on a fixed pair. Their initial error is measured at that proposal. Only the local methods received injected offsets. The figures show display samples from the archived clouds."
                )
                + geometry("geometry_method_contrast")
                + geometry("geometry_converged_miss"),
            )
        )
    results.update(
        experiment_parameters=pd.DataFrame(
            PARAMETERS, columns=["Parameter", "Unit", "Baseline", "Variant", "Meaning"]
        ),
        pipeline_definitions=pd.DataFrame(
            PIPELINES,
            columns=[
                "Pipeline",
                "Descriptors and matches",
                "Pose estimator",
                "Refinement",
                "Decision",
                "Compute",
            ],
        ),
        sensitivity_design=pd.DataFrame(
            SENSITIVITY,
            columns=["Parameter", "Baseline to variant", "Affected computation"],
        ),
        reference_definitions=pd.DataFrame(
            [
                ("Own T0", "Same method aligned from G"),
                ("Common plane T0", "Point-to-plane ICP aligned from G"),
                ("Supplied G", "Dataset georeference in the crop frame"),
            ],
            columns=["Reference", "Construction"],
        ),
        strict_relaxed=ref[["own", "relaxed", "n"]].reset_index(),
    )
    for name, material in results.items():
        material.to_csv(t / f"summary_{name}.csv", index=False)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(t.glob("*.csv")):
            entry = zipfile.ZipInfo(path.name)
            z.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    main.append(
        html_section(
            "appendix",
            "".join(disclosure(title, body) for title, body in supp)
            + download(
                "study-tables.zip",
                "application/zip",
                archive.getvalue(),
                "Download all source and report tables (ZIP)",
            ),
        )
    )
    nav = "".join(
        f'<a href="#{k}">{letter} · {title}</a>' for k, letter, title in SECTIONS
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITLE}</title>
    <style>{(ROOT / "course.css").read_text()}</style><body><header><a href="#top">LiDAR registration</a><button id="mode" hidden>Static view</button><button onclick="print()">Print</button><details id="menu"><summary>Contents</summary><nav>{nav}</nav></details></header>
    <main id="top"><div class="hero"><small>Hebrew University of Jerusalem · Deep Learning for 3D Computer Vision</small><h1>{TITLE}</h1><p>Munich · TUM-MLS-2016 and Bavarian airborne LiDAR</p><a href="#local">Read the local results ↓</a></div>{"".join(main)}</main><footer><a href="#top">Back to overview ↑</a></footer><script>{(ROOT / "course.js").read_text()}</script></body></html>"""
    for token in ["@@FIG@@", "@@TABLE@@"]:
        numbers = iter(range(1, page.count(token) + 1))
        page = re.sub(token, lambda _: str(next(numbers)), page)
    export(out, indexed, TITLES, results, contexts, plot_data)
    (out / "index.html").write_text(page)
    (out / "summary.txt").write_text(
        TITLE + "\n\n" + evidence + "\n\n" + cfg["limits"] + "\n"
    )
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                **counts,
                shared_sites=sites,
                starts_per_method=n,
                chapters=list(indexed),
                sections=[s[2] for s in SECTIONS],
                layout="course",
            ),
            indent=2,
        )
    )
