"""Presentation tables for the stored Munich trials."""


def render_tables(results, labels, table):
    l = results["local_results"].copy()
    l.method = l.method.map(labels)
    for col in ("own", "plane", "georef", "relaxed_own"):
        l[col] = [f"{v} ({100 * v / n:.1f}%)" for v, n in zip(l[col], l.starts)]
    l = l.rename(
        columns=dict(
            method="Method",
            sites="Sites",
            starts="Starts",
            own="Strict own",
            plane="Strict plane",
            georef="Strict G",
            relaxed_own="Relaxed own",
            median_translation_own_m="Median Δt, own (m)",
            median_abs_yaw_own_deg="Median |yaw|, own (°)",
            median_ms="Median (ms)",
            p90_ms="P90 (ms)",
        )
    )
    g = results["coarse_results"].copy()
    g.method = g.method.map(labels)
    g.columns = [
        "Method",
        "Pairs",
        "First proposal",
        "Final recovery",
        "Accepted miss",
        "No pose",
        "Median (s)",
    ]
    q = results["final_error_quantiles"].copy()
    q.method = q.method.map(labels)
    s = results["parameter_sensitivity"].copy()
    s.method = s.method.map(labels)
    s = s[
        [
            "stage",
            "method",
            "sites",
            "n",
            "baseline_percent",
            "variant_percent",
            "delta_pp",
            "gains",
            "losses",
        ]
    ]
    s.columns = [
        "Variant",
        "Method",
        "Sites",
        "Starts",
        "Baseline (%)",
        "Variant (%)",
        "Δ (pp)",
        "Gains",
        "Losses",
    ]
    site = results["site_results"]
    methods = ["icp", "plane_icp", "gicp", "vgicp"]
    loc = site[
        ["scan", "initial_overlap", "prior_error_m", "shared", "starts_per_method"]
    ].copy()
    loc.columns = [
        "Scan",
        "Overlap at G",
        "Prior error (m)",
        "Shared",
        "Starts / method",
    ]
    for m in methods:
        loc[labels[m]] = [
            f"{'pass' if eligible else 'fail'} / {rate:.0%}"
            if rate == rate
            else f"{'pass' if eligible else 'fail'} / —"
            for rate, eligible in zip(site[m + "_plane_rate"], site[m + "_T0_pass"])
        ]
    coarse = site[["scan"] + [c for c in site if c.startswith("coarse_")]].copy()
    coarse.columns = ["Scan"] + [
        labels[c.removeprefix("coarse_")] for c in coarse.columns[1:]
    ]
    quality = results["site_reference_quality"].copy()
    quality["value"] = [
        f"{r.T0_shift_m:.2f} / {r.T0_rotation_deg:.2f} / {r.T0_overlap:.2f}"
        for r in quality.itertuples()
    ]
    quality = (
        quality.pivot(index="scan", columns="method", values="value")
        .rename(columns=labels)
        .reset_index()
    )
    res = results["failed_start_rescue"].query("offset=='All'").copy()
    for c in ["rescue_fraction", "oracle_fraction"]:
        res[c] *= 100
    res = res[
        [
            "local",
            "coarse",
            "starts",
            "misses",
            "potential_rescues",
            "rescue_fraction",
            "oracle_fraction",
        ]
    ].replace({"local": labels, "coarse": labels})
    res.columns = [
        "Local",
        "Coarse",
        "Starts",
        "Local misses",
        "Potential rescues",
        "Misses covered (%)",
        "Oracle success (%)",
    ]
    return dict(
        local=table(l),
        coarse=table(g),
        quant=table(q),
        sensitivity=table(s),
        locations=table(loc),
        decisions=table(coarse),
        quality=table(quality),
        rescue=table(res),
    )
