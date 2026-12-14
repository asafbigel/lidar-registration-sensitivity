"""Additional paired comparisons and case studies for the same report."""

import json, itertools
import numpy as np, pandas as pd
from story import fig, label, teal, blue, orange, ink, require


def geography(t, rd, add, p):
    if not (t / "site_map.csv").exists():
        return
    d = rd("site_map")
    require(set(d.scan) == set(p.scan), "Site map mismatch")
    f, ax = fig()
    for r in d.itertuples():
        ax.plot(
            [r.east, r.prior_east],
            [r.north, r.prior_north],
            color="#aabbc1",
            lw=1,
            zorder=0,
        )
    ax.scatter(d.prior_east, d.prior_north, marker="+", color=ink, label="Crop center")
    for (k, v), c in zip(d.groupby("split"), itertools.cycle([teal, orange, blue])):
        ax.scatter(v.east, v.north, color=c, label=k + " (" + str(len(v)) + ")")
    ax.set(aspect="equal", xlabel="East (m)", ylabel="North (m)")
    ax.legend(frameon=False)
    dist = np.hypot(d.east - d.prior_east, d.north - d.prior_north)
    add(
        "sites",
        "Sampling",
        "Where does the search begin?",
        f"The lines link each site to its crop center. Horizontal prior errors range from {dist.min():.1f} to {dist.max():.1f} m. The crop stays fixed as the local initial pose changes. Nearby sites may share much of their map.",
        f,
        "Local metric coordinates · colors show the historical split",
        d,
    )


def paired(h, methods, add):
    a = h.pivot(index=["scan", "trial"], columns="method", values="plane")
    rows = []
    for m, k in itertools.combinations(methods, 2):
        x, y = a[m], a[k]
        rows.append(
            dict(
                pair=label(m) + " / " + label(k),
                both=int((x & y).sum()),
                first=int((x & ~y).sum()),
                second=int((~x & y).sum()),
                neither=int((~x & ~y).sum()),
            )
        )
    if not rows:
        return
    d = pd.DataFrame(rows)
    f, ax = fig()
    d.set_index("pair").plot.barh(
        ax=ax, stacked=True, color=[teal, blue, orange, "#dce5e7"]
    )
    ax.set(xlabel="Matched starts", ylabel="")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    best = h.groupby("method").plane.sum().nlargest(2)
    m, k = best.index
    add(
        "paired",
        "Paired outcomes",
        "Do the methods recover the same starts?",
        f"The two highest counts were {label(m)} ({best[m]}) and {label(k)} ({best[k]}). Both recovered {int((a[m] & a[k]).sum())} of {len(a):,} matched starts. The two middle segments count starts recovered by only one method. Repeated starts share geometry.",
        f,
        "Shared plane reference · first and second follow the order in each row",
        d,
    )


def rescue(h, q, methods, add):
    rows = []
    for m in methods:
        failed = set(h[(h.method == m) & ~h.plane].scan)
        for k, v in q.groupby("method"):
            a = v[v.scan.isin(failed)]
            rows.append(
                dict(
                    local=m,
                    initializer=k,
                    sites_with_a_miss=len(a),
                    recovered=int(a.plane.sum()),
                )
            )
    d = pd.DataFrame(rows)
    f, ax = fig()
    names = sorted(q.method.unique())
    v = d.pivot(index="local", columns="initializer", values="recovered").loc[
        methods, names
    ]
    n = d.pivot(index="local", columns="initializer", values="sites_with_a_miss").loc[
        methods, names
    ]
    ax.imshow(v / n.replace(0, np.nan), vmin=0, vmax=1, cmap="BuGn", aspect="auto")
    for i, j in np.ndindex(v.shape):
        ax.text(
            j,
            i,
            f"{v.iloc[i, j]}/{n.iloc[i, j]}" if n.iloc[i, j] else "—",
            ha="center",
            va="center",
            color="white" if v.iloc[i, j] > 0.6 * n.iloc[i, j] else ink,
        )
    ax.set(
        yticks=range(len(methods)),
        yticklabels=list(map(label, methods)),
        xticks=range(len(names)),
        xticklabels=list(map(label, names)),
        ylabel="Local method",
    )
    ax.tick_params(axis="x", labelrotation=22)
    add(
        "rescue",
        "Recovery after a miss",
        "Can a fixed proposal help at a difficult site?",
        "Each row includes the shared sites where the local method missed at least one start. A site counts once if its stored coarse estimate falls within tolerance. This describes potential rescue. It assumes a failure can be identified and does not test a deployed switching rule.",
        f,
        "Recovered sites / sites with a local miss · plane reference throughout",
        d,
    )


def cases(out, q, add):
    path = out / "failure_examples.json"
    if path.exists():
        ids = [c["scan"] for c in json.loads(path.read_text())["cases"]]
        policy = "The archive selects the first scheduled site in each observed example category."
    else:
        ids = list(dict.fromkeys(q.groupby(["accepted", "plane"]).scan.first()))
        policy = (
            "Each observed decision category contributes its first site when available."
        )
    g = pd.read_csv(out / "tables/global_checks.csv", dtype={"scan": str})
    g = g[(g.stage == "primary") & g.scan.isin(ids)]
    methods = sorted(g.method.unique())
    f, ax = fig()
    for i, s in enumerate(ids):
        for j, k in enumerate(methods):
            r = g[(g.scan == s) & (g.method == k)].iloc[0]
            text, c = (
                ("Excluded", "#e8eaea")
                if not r.valid
                else ("No pose", "#cddde7")
                if not r.accepted
                else ("Recovered", "#85d3bb")
                if r.plane
                else ("Miss", "#f4b784")
            )
            ax.add_patch(
                __import__("matplotlib").patches.Rectangle(
                    (j - 0.49, i - 0.48), 0.98, 0.96, color=c
                )
            )
            ax.text(j, i, text, ha="center", va="center", fontsize=10)
    ax.set(
        xlim=(-0.5, len(methods) - 0.5),
        ylim=(len(ids) - 0.5, -0.5),
        xticks=range(len(methods)),
        xticklabels=list(map(label, methods)),
        yticks=range(len(ids)),
        yticklabels=ids,
        ylabel="Site",
    )
    ax.tick_params(axis="x", labelrotation=20)
    add(
        "examples",
        "Individual cases",
        "Which outcomes disappear in an average?",
        policy
        + " A miss means the method returned an inaccurate pose. No pose includes rejection or failure to find a solution. An excluded site lacks a usable plane reference.",
        f,
        "Selected examples illustrate decision types and do not estimate prevalence.",
        g[["scan", "method", "valid", "accepted", "plane", "G", "status"]],
    )


def uncertainty(h, methods, add):
    a = h.pivot(index=["scan", "trial"], columns="method", values="plane").reset_index()
    if "block" in h and h.block.notna().all():
        a["cluster"] = a.scan.map(h.groupby("scan").block.first())
        unit = "spatial blocks"
    else:
        a["cluster"] = a.scan
        unit = "sites"
    groups = a.groupby("cluster")
    n = len(groups)
    if n < 2:
        return
    rng = np.random.default_rng(2601)
    draw = rng.integers(n, size=(4000, n))
    rows = []
    for m, k in itertools.combinations(methods, 2):
        delta = (groups[m].sum() - groups[k].sum()).to_numpy()
        sizes = groups.size().to_numpy()
        boot = delta[draw].sum(axis=1) / sizes[draw].sum(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975]) * 100
        rows.append(
            dict(
                pair=label(m) + " − " + label(k),
                difference_pp=100 * delta.sum() / sizes.sum(),
                low=lo,
                high=hi,
                clusters=n,
            )
        )
    d = pd.DataFrame(rows)
    f, ax = fig()
    ax.hlines(d.pair, d.low, d.high, color=teal, lw=3)
    ax.scatter(d.difference_pp, d.pair, color=ink, s=48, zorder=3)
    ax.axvline(0, color=orange, ls=":")
    ax.set(xlabel="Paired recovery difference (percentage points)")
    add(
        "uncertainty",
        "Sampling uncertainty",
        "How stable are the differences?",
        f"To estimate each interval, we resampled the {n} observed {unit} with replacement and kept the starts within each unit paired. The dot is the pooled difference. With few units and shared geometry these intervals describe variation in this sample. They cannot establish transfer to a new region.",
        f,
        "Illustrative 95% percentile intervals · 4,000 draws · seed 2601",
        d,
    )


def components(t, rd, add):
    if not (t / "component_times.csv").exists():
        return
    d = rd("component_times")
    d = d[d.stage == "primary"]
    f, ax = fig()
    v = d.set_index("method")[
        ["median_pair_prep_s", "median_descriptor_s", "median_solver_s"]
    ].rename(
        index=label,
        columns={
            "median_pair_prep_s": "Pair preparation",
            "median_descriptor_s": "Descriptor stage",
            "median_solver_s": "Solver stage",
        },
    )
    v.plot.barh(ax=ax, color=[orange, blue, teal], width=0.75)
    ax.set(xlabel="Median seconds per scheduled pair", ylabel="")
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        fontsize=10,
    )
    add(
        "components",
        "Runtime breakdown",
        "Where is time spent?",
        f"These timings cover all {int(d.n.max())} scheduled pairs, including excluded references. The descriptor stage includes proposal work for native methods. Component medians need not sum to the median total. The data table also reports the 90th percentile of warm-map cost.",
        f,
        "Separate component medians · recorded historical execution",
        d,
    )
