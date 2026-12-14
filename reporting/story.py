"""Data-driven chapters. Print and screen consume the same figures, captions and counts."""

import html
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

esc = html.escape
ink = "#142f42"
teal = "#007c77"
blue = "#3761ae"
orange = "#ba5025"
purple = "#805796"
palette = [orange, teal, blue, purple, "#887008"]
names = dict(
    icp="Point ICP",
    plane_icp="Plane ICP",
    gicp="GICP",
    vgicp="VGICP",
    ndt="NDT",
    geo="Geo native",
    fpfh="FPFH",
    geo_plus="Geo Plus",
    fpfh_plus="FPFH Plus",
    normalized_native="Normalized native",
)
label = lambda m: names.get(m, m)
plt.rcParams.update(
    {
        "font.size": 12,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "#c3d0d5",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "svg.hashsalt": "registration",
        "svg.fonttype": "none",
        "font.family": "DejaVu Sans",
    }
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fig(n=1, m=1):
    return plt.subplots(n, m, figsize=(8.3, 5.6), layout="constrained")


def pct(ax):
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="y", alpha=0.23)
    ax.set_axisbelow(True)


def grouped(d, cols, ylabel):
    f, ax = fig()
    d[cols].rename(index=label).plot.bar(
        ax=ax, color=[teal, blue, orange, purple], rot=0, width=0.75
    )
    ax.set(xlabel="", ylabel=ylabel)
    pct(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    return f


def load(t):
    def rd(k):
        return pd.read_csv(t / (k + ".csv"), dtype={"scan": str}, low_memory=False)

    l, c = rd("local_trials"), rd("local_checks")
    keys = ["stage", "scan", "method", "trial"]
    for v in [l, c]:
        require(
            not v[keys].isna().any().any() and not v.duplicated(keys).any(),
            "Missing or duplicate local key",
        )
    z = l.merge(
        c[keys + ["own", "plane", "G", "valid", "common", "converged"]],
        on=keys,
        suffixes=("", "_check"),
        how="outer",
        indicator=True,
    )
    require(z._merge.eq("both").all(), "Mismatched local key sets")
    for a, b in [
        ("success", "own"),
        ("common_plane_success", "plane"),
        ("common", "common_check"),
        ("converged", "converged_check"),
    ]:
        require(z[a].equals(z[b]), "Inconsistent " + a)
    for k in [
        "own",
        "plane",
        "G",
        "common",
        "valid",
        "eligible",
        "converged",
        "relaxed",
    ]:
        require(z[k].dtype == bool, "Expected boolean " + k)
    require(
        np.isfinite(
            z[
                [
                    "translation",
                    "yaw",
                    "translation_error_m",
                    "yaw_error_deg",
                    "solver_s",
                    "georef_overlap",
                ]
            ]
        )
        .all()
        .all(),
        "Nonfinite local metric",
    )
    require(
        ((z.translation_error_m < 1) & (z.yaw_error_deg.abs() < 5)).equals(z.own),
        "Strict threshold mismatch",
    )
    p = z[z.stage == "primary"].copy()
    require(
        set(p.method) - {"ndt"} == {"icp", "plane_icp", "gicp", "vgicp"},
        "Expected the four study methods with optional NDT",
    )
    require(
        len(p) > 0 and not ((p.translation == 0) & (p.yaw == 0)).any(),
        "Need nonzero primary starts",
    )
    require(
        p.groupby(["scan", "trial"]).method.nunique().eq(p.method.nunique()).all(),
        "Unpaired local starts",
    )
    require(
        p.groupby(["scan", "trial"])[["translation", "yaw"]]
        .nunique()
        .eq(1)
        .all()
        .all(),
        "Different perturbations",
    )
    require(
        p.groupby("scan")[["common", "valid"]].nunique().eq(1).all().all(),
        "Inconsistent site eligibility",
    )
    require(
        p.common.equals(p.groupby("scan").eligible.transform("all")),
        "Incorrect common mask",
    )
    b = rd("global_checks") if (t / "global_checks.csv").exists() else pd.DataFrame()
    if len(b):
        require(not b.duplicated(keys[:3]).any(), "Duplicate global decision")
        for k in ["valid", "accepted", "plane", "G"]:
            require(b[k].dtype == bool, "Expected boolean " + k)
        require(
            not ((b.plane | b.G) & ~b.accepted).any(), "Missing pose counted as success"
        )
        g = b[b.stage == "primary"]
        require(
            set(g.scan) == set(p.scan)
            and len(g) == p.scan.nunique() * g.method.nunique(),
            "Incomplete global coverage",
        )
        require(
            g.valid.eq(g.scan.map(p.groupby("scan").valid.first())).all(),
            "Reference eligibility mismatch",
        )
    return z, p, b, rd


def render(cfg, out, geometry_root=None):
    t = out / "tables"
    charts = out / "figures"
    charts.mkdir()
    z, p, b, rd = load(t)
    counts = dict(
        sites=p.scan.nunique(),
        primary_trials=len(p),
        total_trials=len(z),
        global_rows=len(b),
    )
    for k, v in cfg.get("expected", {}).items():
        require(counts[k] == v, "Unexpected " + k)
    h = p[p.common].copy()
    require(
        len(h) > 0,
        "No sites with valid references for all methods. Inspect the raw reference flags.",
    )
    h["joint"] = h.own & h.converged
    methods = sorted(
        h.method.unique(), key=lambda k: list(names).index(k) if k in names else 100
    )
    require(len(methods) <= 5, "This protocol supports up to five local methods")
    cols = dict(zip(methods, palette))
    n = len(h) // len(methods)
    sites = h.scan.nunique()
    q = b[(b.stage == "primary") & b.valid].copy() if len(b) else b
    omit = cfg.get("exclude", [])
    require(set(omit) <= set(p.scan), "Unknown excluded scan")
    chapters = []

    def add(key, section, title, body, f, caption, frame):
        if cfg.get("name") == "Munich · TUM-MLS-2016" and "ndt" not in methods:
            from course_report import TITLES

            sample = f"{sites} shared sites · {n:,} starts per method"
            if key in ("distance", "heading"):
                sample = f"{sites} sites · {frame['size'].min()}–{frame['size'].max()} starts per method per level"
            elif key in ("decisions", "initializers", "cost"):
                sample = f"{q.scan.nunique()} eligible scan–map pairs per pipeline"
            elif key in ("sites", "quality", "components"):
                sample = f"{counts['sites']} scheduled sites"
            elif key == "settings":
                sample = f"{frame.sites.min()}–{frame.sites.max()} sites · {frame.n.min()}–{frame.n.max()} matched starts per contrast"
            elif key == "shuffle":
                sample = f"{len(frame)} paired sites · original and shuffled matches"
            elif key == "examples":
                sample = f"{frame.scan.nunique()} selected examples"
            elif key == "exclusion":
                sample = "Full sample and exclusion of the calibration scan · see group denominators"
            elif key == "rescue":
                sample = (
                    "Pairs at sites with a local miss · each cell shows its denominator"
                )
            f.suptitle(TITLES[key] + "\n" + sample, fontsize=12)
            from asset_export import save_figure

            save_figure(f, charts, key)
        else:
            f.savefig(charts / (key + ".svg"), metadata={"Date": None})
            f.savefig(charts / (key + ".png"), dpi=175)
        plt.close(f)
        frame.to_csv(t / ("report_" + key + ".csv"), index=False)
        chapters.append(
            dict(
                key=key,
                section=section,
                title=title,
                body=body,
                caption=caption,
                frame=frame,
            )
        )

    if (t / "cohorts.csv").exists():
        a = rd("cohorts")
        a = a[a.cohort.isin(["original_four", "paired_five"])].copy()
        a["rate"] = a.plane / a.n
        f, ax = fig()
        v = a.pivot(index="method", columns="cohort", values="rate").reindex(methods)
        v.index = v.index.map(label)
        old = a[a.cohort == "original_four"].iloc[0]
        v.columns = [
            f"Original four · {old.sites} sites",
            f"Paired five · {sites} sites",
        ]
        v.plot.barh(ax=ax, color=[blue, teal])
        ax.set(xlim=(0, 1), xlabel="Recovery against the plane reference", ylabel="")
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.legend(loc="lower right", fontsize=9)
        add(
            "cohorts",
            "Study extension",
            "Which starts are comparable?",
            f"The original comparison retains {old.n:,} starts per method. Requiring an eligible NDT reference leaves {n:,}. The same stored poses are scored in both groups. Changes for the original methods reflect site selection. The following primary local comparisons use the five-way intersection. "
            + cfg.get("cohort_note", ""),
            f,
            "NDT appears only in the extension. Global comparisons retain their original eligibility rule.",
            a,
        )

    def curves(axis, fixed, unit):
        d = (
            h[h[fixed] == 0]
            .groupby(["method", axis])
            .plane.agg(["sum", "size", "mean"])
            .reset_index()
        )
        f, ax = fig()
        for m in methods:
            a = d[d.method == m]
            ax.plot(
                a[axis],
                a["mean"],
                marker="o",
                ms=8,
                lw=2.7,
                color=cols[m],
                label=label(m),
            )
        ax.set(
            xticks=sorted(d[axis].unique()),
            xlabel=unit,
            ylabel="Recovery against plane reference",
        )
        pct(ax)
        ax.legend(
            frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12)
        )
        return f, d

    f, d = curves("translation", "yaw", "Initial horizontal displacement (m)")
    lo, hi = d.translation.min(), d.translation.max()

    def span(x):
        a = d[d.translation == x]["mean"]
        return (
            f"{a.min():.0%} to {a.max():.0%}"
            if a.min() != a.max()
            else f"{a.min():.0%}"
        )

    add(
        "distance",
        "Initial position",
        "How far can registration recover?",
        f"With yaw held fixed, recovery across methods was {span(lo)} at {lo:g} m and {span(hi)} at {hi:g} m. Each point measures a tested offset. Lines connect observations.",
        f,
        "Pure translation · common plane reference · shared sites",
        d,
    )
    from more import geography, paired, rescue, cases, uncertainty, components

    geography(t, rd, add, p)
    f, d = curves("yaw", "translation", "Initial absolute yaw (degrees)")
    add(
        "heading",
        "Initial heading",
        "What changes when only yaw is wrong?",
        f"The same {sites} eligible sites are tested with no injected translation. Repeated signs can yield identical starts. Each distinct start counts once. The zero start supplies the reference and is excluded.",
        f,
        "Pure yaw · denominators are listed in the chart data",
        d,
    )
    grid = (
        h.groupby(["method", "translation", "yaw"])
        .plane.agg(["sum", "size", "mean"])
        .reset_index()
    )
    f, axes = fig(2, 3 if len(methods) == 5 else 2)
    cmap = LinearSegmentedColormap.from_list("sea", ["#ecf4f2", "#80c8bb", "#07505a"])
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, m in zip(axes.flat, methods):
        ax.set_visible(True)
        v = grid[grid.method == m].pivot(
            index="yaw", columns="translation", values="mean"
        )
        ax.imshow(v, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set(
            xticks=range(len(v.columns)),
            xticklabels=[f"{x:g}" for x in v.columns],
            yticks=range(len(v)),
            yticklabels=[f"{x:g}" for x in v.index],
            title=label(m),
        )
        for (i, j), x in np.ndenumerate(v.values):
            ax.text(
                j,
                i,
                "—" if np.isnan(x) else f"{x:.0%}",
                ha="center",
                va="center",
                fontsize=8 if len(methods) == 5 else 10,
                color="white" if x > 0.69 else ink,
            )
    f.supxlabel("Horizontal offset (m)", fontsize=12)
    f.supylabel("Absolute yaw (degrees)", fontsize=12)
    add(
        "grid",
        "Combined perturbations",
        "Where do both errors matter?",
        f"Darker cells indicate more recovered poses. Each method faces the same {n:,} starts across the grid. A dash means the cell was not scored. A measured zero means every attempt missed.",
        f,
        "Strict recovery · same plane reference across all four panels"
        if len(methods) == 4
        else "Strict recovery · shared plane reference",
        grid,
    )
    r = (
        h.groupby("method")[["own", "plane", "G", "relaxed", "joint", "converged"]]
        .sum()
        .loc[methods]
    )
    r["n"] = n
    v = (
        r[["own", "plane", "G"]]
        .div(n)
        .rename(
            columns={
                "own": "Own reference",
                "plane": "Plane reference",
                "G": "Georeference",
            }
        )
    )
    add(
        "references",
        "Reference choice",
        "Which pose counts as recovery?",
        f"Strict recovery requires 3D translation below 1 m and absolute yaw below 5°. Each method’s own reference measures how closely the solver returns to its original endpoint. The shared plane reference can favor plane ICP. Agreement with supplied georeferencing is a separate measurement.",
        grouped(v, list(v), "Fraction of shared starts"),
        "All comparisons use identical starts. Absolute accuracy would require an independent survey reference.",
        r.reset_index(),
    )
    paired(h, methods, add)
    uncertainty(h, methods, add)
    states = pd.DataFrame(
        {
            "Recovered and converged": r.joint,
            "Recovered, no convergence": r.own - r.joint,
            "Missed, converged": r.converged - r.joint,
            "Missed, no convergence": n - r.own - r.converged + r.joint,
        }
    )
    require(
        states.sum(axis=1).eq(n).all(), "Stopping outcomes must partition all starts"
    )
    f, ax = fig()
    (states / n).rename(index=label).plot.barh(
        stacked=True, ax=ax, color=[teal, blue, orange, "#cad6d6"]
    )
    ax.set(xlabel="Fraction of shared starts", ylabel="", xlim=(0, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        fontsize=9,
    )
    m = (r.own - r.joint).idxmax()
    add(
        "stopping",
        "Solver diagnostics",
        "Registration Recovery vs. Solver Convergence",
        f"{label(m)} recovered {r.loc[m, 'own']} starts against its own reference. Of these, {r.loc[m, 'joint']} met the solver stopping rule. The four segments partition all {n:,} starts per method.",
        f,
        "Strict own-reference recovery and the recorded optimizer flag",
        states.reset_index(),
    )
    f, ax = fig()
    quant = []
    for m in methods:
        a = h[h.method == m]
        x = np.sort(a.translation_error_m)
        ax.step(
            x,
            np.arange(1, len(x) + 1) / len(x),
            where="post",
            color=cols[m],
            lw=2.4,
            label=label(m),
        )
        for k in [
            "translation_error_m",
            "x_error_m",
            "y_error_m",
            "z_error_m",
            "yaw_error_deg",
            "pitch_error_deg",
            "roll_error_deg",
            "rotation_error_deg",
            "nn_rmse_m",
            "inlier_rmse_1m",
            "overlap_1m",
        ]:
            if k in a:
                quant.append(
                    dict(
                        method=m,
                        metric=k,
                        **{
                            str(u): a[k].quantile(u)
                            for u in [0.25, 0.5, 0.75, 0.9, 0.95]
                        },
                    )
                )
    ax.set_xscale("symlog", linthresh=0.01)
    ax.axvline(1, color=ink, ls=":", lw=1.4)
    ax.set(
        xlabel="Translation error (m, logarithmic above 0.01)",
        ylabel="Fraction at or below error",
    )
    pct(ax)
    ax.legend(frameon=False)
    add(
        "errors",
        "Residuals",
        "How large are the misses?",
        "Read each curve vertically at a chosen translation tolerance. The dotted line marks 1 m. The actual recovery criterion also checks yaw, so the height here can exceed strict recovery.",
        f,
        "Own references · accompanying table includes component and fit quantiles",
        pd.DataFrame(quant),
    )
    f, ax = fig()
    u = h.groupby(["scan", "method", "georef_overlap"]).plane.mean().reset_index()
    for m in methods:
        a = u[u.method == m]
        ax.scatter(
            a.georef_overlap, a.plane, s=58, alpha=0.8, color=cols[m], label=label(m)
        )
    ax.set(
        xlabel="Source fraction within 1 m of target at georeference",
        ylabel="Site recovery fraction",
        xlim=(
            max(-0.02, u.georef_overlap.min() - 0.03),
            min(1.02, u.georef_overlap.max() + 0.03),
        ),
    )
    pct(ax)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    add(
        "overlap",
        "Scene geometry",
        "Does overlap predict recovery?",
        "Each dot represents one method at one site. Overlap is measured from source to target before fitting. A high final overlap can occur at an incorrect pose. Shared scene geometry makes repeated starts dependent.",
        f,
        "Site-level observations · coincident dots can overlap",
        u,
    )
    if (t / "reference_quality.csv").exists():
        a = rd("reference_quality")
        a = a[a.stage == "primary"]
        f, ax = fig()
        for k, m in enumerate(methods):
            w = a[a.method == m].sort_values("translation_error_m")
            for flag, marker in [(True, "o"), (False, "x")]:
                v = w[w.eligible == flag]
                ax.scatter(
                    v.translation_error_m,
                    k + np.linspace(-0.18, 0.18, len(v)),
                    marker=marker,
                    color=cols[m] if flag else ink,
                    s=45,
                )
        ax.set(
            yticks=range(len(methods)),
            yticklabels=list(map(label, methods)),
            xlabel="Reference shift from georeference (m)",
        )
        ax.grid(axis="x", alpha=0.2)
        add(
            "quality",
            "Reference screening",
            "Which sites enter the comparison?",
            f"{sites} of {counts['sites']} sites pass every local reference check. The screen considers convergence, inlier count, overlap, shift, rotation and conditioning. Exclusions can change the sample difficulty.",
            f,
            "Circles pass the screen. Crosses mark exclusions. Vertical jitter separates observations.",
            a[
                [
                    "scan",
                    "method",
                    "eligible",
                    "translation_error_m",
                    "rotation_error_deg",
                    "flags",
                ]
            ],
        )
    if len(q):
        g = q.groupby("method").agg(
            n=("scan", "size"),
            accepted=("accepted", "sum"),
            plane=("plane", "sum"),
            georef=("G", "sum"),
            calls=("calls", "sum"),
            median_seconds=("seconds", "median"),
        )
        w = pd.DataFrame(
            {
                "Recovered": g.plane,
                "Accepted miss": g.accepted - g.plane,
                "No accepted pose": g.n - g.accepted,
            }
        )
        f, ax = fig()
        w.rename(index=label).plot.barh(
            stacked=True, ax=ax, color=[teal, "#d98450", "#cbd7db"], width=0.65
        )
        for bars in ax.containers:
            ax.bar_label(
                bars,
                labels=[str(int(x)) if x else "" for x in bars.datavalues],
                label_type="center",
                color="white" if bars == ax.containers[0] else ink,
            )
        ax.set(xlabel="Number of eligible sites", ylabel="")
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=3,
            fontsize=10,
        )
        winners = ", ".join(label(x) for x in g.index[g.plane == g.plane.max()])
        add(
            "decisions",
            "Coarse registration",
            "How often does the final pose recover?",
            f"The highest count was {g.plane.max()} of {q.scan.nunique()} eligible sites ({winners}). Each fixed pair contributes one decision per method. Rejections and missing solutions count as misses.",
            f,
            "Final decisions against the shared plane reference",
            g.reset_index(),
        )
        if (t / "before_after.csv").exists():
            a = rd("before_after")
            v = a.groupby("method")[["first_plane", "final_plane", "final_G"]].sum()
            require(
                v.final_plane.equals(g.plane) and v.final_G.equals(g.georef),
                "Before/after counts disagree",
            )
            f, ax = fig()
            v.rename(
                index=label,
                columns={
                    "first_plane": "First vs plane",
                    "final_plane": "Final vs plane",
                    "final_G": "Final vs georeference",
                },
            ).plot.barh(ax=ax, color=[blue, teal, orange], width=0.75)
            ax.set(xlabel="Recovered sites", ylabel="")
            ax.legend(
                frameon=False,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.12),
                ncol=3,
                fontsize=10,
            )
            note = cfg.get("notes", "")
            if {"geo_plus", "fpfh_plus"} <= set(g.index):
                both = q.pivot(index="scan", columns="method", values="plane")
                note += f" The two Plus methods succeeded at {int((both.geo_plus & both.fpfh_plus).sum())} sites in common."
            add(
                "initializers",
                "Proposal and refinement",
                "What changes after refinement?",
                note
                or "Compare the initial proposal with the final decision and inspect the influence of the scoring reference.",
                f,
                "First means the first screened mode for Plus and the single coarse proposal otherwise.",
                v.reset_index(),
            )
        rescue(h, q, methods, add)
        cases(out, q, add)
        if (t / "shuffle.csv").exists():
            a = rd("shuffle")
            a = a[a.valid]
            f, ax = fig()
            w = pd.DataFrame(
                [[int(x.success), int(x.shuffled_success)] for x in a.itertuples()],
                index=a.scan,
                columns=["Original", "Shuffled"],
            )
            ax.imshow(
                w,
                cmap=LinearSegmentedColormap.from_list("binary", ["#e0e9eb", teal]),
                aspect="auto",
                vmin=0,
                vmax=1,
            )
            ax.set(
                xticks=[0, 1],
                xticklabels=w.columns,
                yticks=range(len(w)),
                yticklabels=w.index,
            )
            for (i, j), x in np.ndenumerate(w.values):
                ax.text(
                    j,
                    i,
                    "Recovered" if x else "Miss",
                    ha="center",
                    va="center",
                    color="white" if x else ink,
                )
            add(
                "shuffle",
                "Correspondence control",
                "What survives shuffling?",
                f"Geo Plus recovered {a.success.sum()} of {len(a)} sites with intact matches and {a.shuffled_success.sum()} after target matches were permuted. The network-selected points, weights and geometric search remain. One permutation cannot isolate the causal contribution of the network.",
                f,
                "Paired sites · each cell includes the final acceptance decision",
                a,
            )
        f, ax = fig()
        g.median_seconds.rename(index=label).plot.barh(ax=ax, color=teal)
        ax.set(ylabel="", xlabel="Median seconds per eligible pair")
        ax.bar_label(ax.containers[0], fmt="%.2f", padding=4)
        ax.margins(x=0.16)
        note = "Elapsed time includes descriptor and solver work. Pair preparation is separate. Shared inference is charged to each path for comparison. Hardware and scheduling affect timings."
        if (t / "network_calls.csv").exists():
            a = rd("network_calls")
            a = a[a.stage == "primary"]
            if len(a):
                note += f" Across scheduled calls, peak recorded GPU allocation reached {a.peak_gpu_memory_bytes.max() / 2**30:.2f} GiB on {', '.join(a.gpu.unique())}."
        add(
            "cost",
            "Compute budget",
            "How much work does each decision take?",
            note,
            f,
            "Median descriptor plus solver time · see the table for refinement counts",
            g.reset_index(),
        )
    components(t, rd, add)
    f, ax = fig()
    v = h.groupby("method").solver_s.quantile([0.5, 0.9]).unstack()
    v.columns = ["Median", "90th percentile"]
    v *= 1000
    v.rename(index=label).plot.barh(ax=ax, color=[teal, blue])
    ax.set(xlabel="Solver time per start (ms)", ylabel="")
    ax.legend(frameon=False)
    add(
        "local_cost",
        "Local timing",
        "What does a local start cost?",
        "These measurements cover solver calls on the shared sample. Pair preparation, normal estimation and construction of reusable search structures can add cost outside a warm call."
        + (
            " NDT measures PCL align only. It ran separately with concurrent jobs. Treat timings as descriptive."
            if "ndt" in methods
            else ""
        ),
        f,
        "Local solver time · median and upper tail",
        v.reset_index(),
    )
    if (t / "matched_sensitivity.csv").exists():
        a = rd("matched_sensitivity")
        a["baseline_percent"] = 100 * a.primary / a.n
        a["variant_percent"] = 100 * a.variant / a.n
        a["stage"] = a.stage.replace(
            {
                "cap10k": "Point limit · 10,000",
                "prior10": "Crop center · extra 10 m",
                "voxel1": "Sampling voxel · 1 m",
                "gate1.5": "Correspondence gate · 1.5 m",
                "gate6": "Correspondence gate · 6 m",
            }
        )
        a["delta_pp"] = 100 * (a.variant - a.primary) / a.n
        v = a.pivot(index="stage", columns="method", values="delta_pp")[methods]
        f, ax = fig()
        v.rename(columns=label).plot.barh(ax=ax, color=palette, width=0.8)
        ax.axvline(0, color=ink, lw=1)
        ax.set(ylabel="", xlabel="Change in recovery (percentage points)")
        ax.legend(
            frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12)
        )
        add(
            "settings",
            "Parameter sensitivity",
            "Which settings change recovery?",
            "Each contrast holds the eligible site and start set fixed within that comparison. A voxel change can affect sampling, map resolution and the reference itself. "
            + cfg.get("settings_note", ""),
            f,
            "Variant minus primary · paired own-reference recovery",
            a,
        )
    if (t / "ndt_sensitivity.csv").exists():
        a = rd("ndt_sensitivity")
        f, ax = fig()
        y = np.arange(len(a))
        for k, name, color, marker in [
            ("primary", "Primary", ink, "o"),
            ("variant", "Variant, own reference", teal, "s"),
            ("fixed_primary_T0", "Variant, fixed reference", orange, "x"),
        ]:
            ax.scatter(a[k] / a.n, y, label=name, color=color, marker=marker, s=65)
        ax.set(
            yticks=y,
            yticklabels=a.stage,
            xlim=(0, 1),
            xlabel="Recovery on matched starts",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.legend(fontsize=9, loc="lower right")
        add(
            "ndt_settings",
            "NDT sensitivity",
            "How much does the reference move?",
            "Each row keeps starts with eligible references in both settings. Squares use the variant’s own zero-start pose. Crosses hold the primary NDT reference fixed in scan coordinates. The 4 m cells improve recovery here, but the main comparison retains the historical 3 m setting.",
            f,
            "One setting changes at a time. Each row uses its own matched denominator.",
            a,
        )
    if omit:
        rows = []
        for title, data in [("Local", h), ("Global", q)]:
            if data.empty:
                continue
            for m, a in data.groupby("method"):
                for k, v in [
                    ("All eligible", a),
                    ("After exclusion", a[~a.scan.isin(omit)]),
                ]:
                    rows.append(
                        dict(
                            group=title,
                            method=m,
                            sample=k,
                            n=len(v),
                            sites=v.scan.nunique(),
                            success=v.plane.sum(),
                            georef=v.G.sum(),
                            rate=v.plane.mean(),
                        )
                    )
        a = pd.DataFrame(rows)
        f, ax = fig()
        a.pivot(index="method", columns="sample", values="rate").rename(
            index=label
        ).plot.barh(ax=ax, color=[teal, blue])
        ax.set(xlabel="Recovery against plane reference", ylabel="", xlim=(0, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.legend(frameon=False, fontsize=10)
        changes = []
        for m in ["geo_plus", "fpfh_plus"]:
            v = a[a.method == m]
            if len(v):
                changes.append(
                    label(m)
                    + " went from "
                    + " to ".join(f"{x.success}/{x.n}" for x in v.itertuples())
                    + "."
                )
        add(
            "exclusion",
            "Sample sensitivity",
            "What changes without " + ", ".join(omit) + "?",
            cfg.get("exclusion_reason", "This comparison excludes the specified sites.")
            + " "
            + " ".join(changes)
            + " Local rates count shared starts. Global rates count eligible pairs.",
            f,
            "Full and reduced samples · references remain fixed",
            a,
        )
    if (t / "public_ndt.csv").exists():
        a = rd("public_ndt")
        f, ax = fig()
        ax.bar(a.trial, a.translation_error_m, color=teal)
        ax.axhline(1, ls=":", color=ink)
        ax.set(
            ylabel="Translation from NDT reference (m)",
            xlabel="Injected translation (m) and yaw (degrees)",
        )
        add(
            "public_ndt",
            "Public three-second sample",
            "A separate check on one submap",
            f"At scan {a.scan.iloc[0]}, {int(a.success_1m_5deg.sum())} of {len(a)} nonzero starts returned within 1 m and 5° of the NDT zero-start pose. This checks execution on the public sample. It provides no independent accuracy estimate and contributes no trials to the Munich comparison.",
            f,
            "Five-metre submap · one location · dotted line marks the translation threshold",
            a,
        )
    findings = [
        f"{label(m)} recovered {int(r.loc[m, 'plane']):,}/{n:,} ({r.loc[m, 'plane'] / n:.1%})"
        for m in r.sort_values("plane", ascending=False).index
    ]
    summary = ". ".join(findings) + ". These counts use the shared plane reference."
    if len(q):
        summary += (
            " Across "
            + str(q.scan.nunique())
            + " eligible sites, "
            + ", ".join(
                f"{label(k)} recovered {int(x.plane.sum())}"
                for k, x in q.groupby("method")
            )
            + "."
        )
    cfg = dict(cfg, findings=summary)
    for metric in ["own", "G", "joint", "relaxed"]:
        h.groupby(["method", "translation", "yaw"])[metric].agg(
            ["sum", "size", "mean"]
        ).reset_index().to_csv(t / ("grid_" + metric + ".csv"), index=False)
    h.groupby(["scan", "method"])[
        ["own", "plane", "G", "joint", "relaxed"]
    ].mean().to_csv(t / "report_site_rates.csv")
    if cfg.get("name") == "Munich · TUM-MLS-2016" and "ndt" not in methods:
        from course_report import publish

        return publish(cfg, out, chapters, counts, sites, n, geometry_root)
    else:
        from layout import publish

    publish(cfg, out, chapters, counts, sites, n)
