"""Secondary analyses of stored decisions, without invoking registration."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

METRICS = {
    "translation_error_m": ("Translation magnitude", "m"),
    "x_error_m": ("X, signed", "m"),
    "y_error_m": ("Y, signed", "m"),
    "z_error_m": ("Z, signed", "m"),
    "abs_yaw_deg": ("Absolute yaw", "deg"),
    "roll_error_deg": ("Roll, signed", "deg"),
    "pitch_error_deg": ("Pitch, signed", "deg"),
    "nn_rmse_m": ("Nearest-neighbor RMSE", "m"),
    "overlap_1m": ("Directional overlap ≤1 m", "fraction"),
}


def read(t, key):
    return pd.read_csv(
        t / (key + ".csv"),
        dtype={"scan": str},
        low_memory=False,
        float_precision="round_trip",
    )


def prepare(t, labels):
    keys = ["scan", "method", "trial"]
    all_local = (
        read(t, "local_trials")
        .query("stage=='primary'")
        .merge(
            read(t, "local_checks").query("stage=='primary'")[keys + ["G", "plane"]],
            on=keys,
            validate="one_to_one",
        )
    )
    h = all_local[all_local.common].copy()
    h["abs_yaw_deg"] = h.yaw_error_deg.abs()
    h["solver_ms"] = 1000 * h.solver_s
    assert (
        h.groupby(keys).size().eq(1).all() and h.plane.eq(h.common_plane_success).all()
    )
    all_global = read(t, "global_checks").query("stage=='primary'")
    g = all_global[all_global.valid]
    hsum = (
        h.groupby("method")
        .agg(
            sites=("scan", "nunique"),
            starts=("scan", "size"),
            own=("success", "sum"),
            plane=("plane", "sum"),
            georef=("G", "sum"),
            relaxed_own=("relaxed", "sum"),
            median_translation_own_m=("translation_error_m", "median"),
            median_abs_yaw_own_deg=("abs_yaw_deg", "median"),
            median_ms=("solver_ms", "median"),
            p90_ms=("solver_ms", lambda s: s.quantile(0.9)),
        )
        .reset_index()
    )
    first = read(t, "before_after").groupby("method").first_plane.sum()
    gsum = (
        g.groupby("method")
        .agg(
            pairs=("scan", "size"),
            final_plane=("plane", "sum"),
            accepted=("accepted", "sum"),
            median_s=("seconds", "median"),
        )
        .reset_index()
    )
    gsum["initial_plane"] = gsum.method.map(first)
    gsum["accepted_miss"] = gsum.accepted - gsum.final_plane
    gsum["no_pose"] = gsum.pairs - gsum.accepted
    gsum = gsum[
        [
            "method",
            "pairs",
            "initial_plane",
            "final_plane",
            "accepted_miss",
            "no_pose",
            "median_s",
        ]
    ]
    responses = g.pivot(index="scan", columns="method", values="plane")
    rows = []
    for m, d in h.groupby("method"):
        for name, slice_ in [
            ("All", d),
            *[(f"{x:g} m", v) for x, v in d.groupby("translation")],
        ]:
            for k in responses:
                fixed = slice_.scan.map(responses[k])
                assert fixed.notna().all()
                misses = ~slice_.plane
                saved = int((misses & fixed).sum())
                rows.append(
                    dict(
                        local=m,
                        coarse=k,
                        offset=name,
                        sites=slice_.scan.nunique(),
                        starts=len(slice_),
                        local_success=int(slice_.plane.sum()),
                        misses=int(misses.sum()),
                        potential_rescues=saved,
                        rescue_fraction=saved / misses.sum()
                        if misses.any()
                        else np.nan,
                        oracle_fraction=(slice_.plane.sum() + saved) / len(slice_),
                    )
                )
    paired = pd.DataFrame(rows)
    quant = []
    for m, v in h.groupby("method"):
        for col, (metric, unit) in METRICS.items():
            quant.append(
                dict(
                    method=m,
                    metric=metric,
                    unit=unit,
                    reference=(
                        "Final MLS to ALS"
                        if col in ["nn_rmse_m", "overlap_1m"]
                        else "Own T0"
                    ),
                    **{f"p{q}": v[col].quantile(q / 100) for q in (25, 50, 75, 90)},
                )
            )
    ref = read(t, "reference_quality").query("stage=='primary'").copy()
    site = (
        all_local.groupby("scan")
        .agg(
            initial_overlap=("georef_overlap", "first"),
            shared=("common", "first"),
            starts_per_method=("trial", "nunique"),
        )
        .reset_index()
    )
    xy = read(t, "site_map")
    xy["prior_error_m"] = np.hypot(xy.east - xy.prior_east, xy.north - xy.prior_north)
    site = site.merge(xy[["scan", "prior_error_m"]], on="scan", validate="one_to_one")
    for m in h.method.unique():
        r = ref[ref.method == m].set_index("scan")
        rate = all_local[all_local.method == m].groupby("scan").plane.mean()
        site[m + "_T0_pass"] = site.scan.map(r.eligible)
        site[m + "_plane_rate"] = site.scan.map(
            rate.where(
                r.eligible & ref[ref.method == "plane_icp"].set_index("scan").eligible
            )
        )
    decisions = all_global.copy()
    decisions["outcome"] = np.select(
        [~decisions.valid, decisions.plane, decisions.accepted],
        ["Excluded", "Recovered", "Miss"],
        default="No pose",
    )
    site = site.merge(
        decisions.pivot(index="scan", columns="method", values="outcome").add_prefix(
            "coarse_"
        ),
        on="scan",
        validate="one_to_one",
    )
    quality = ref[
        [
            "scan",
            "method",
            "eligible",
            "translation_error_m",
            "rotation_error_deg",
            "overlap",
            "flags",
        ]
    ].rename(
        columns={
            "translation_error_m": "T0_shift_m",
            "rotation_error_deg": "T0_rotation_deg",
            "overlap": "T0_overlap",
        }
    )
    return (
        h,
        g,
        dict(
            local_results=hsum,
            coarse_results=gsum,
            failed_start_rescue=paired,
            final_error_quantiles=pd.DataFrame(quant),
            site_results=site,
            site_reference_quality=quality,
        ),
    )


def ecdf(h, col):
    frames = []
    for m, v in h.groupby("method"):
        size = len(v)
        frames.append(
            pd.DataFrame(
                dict(
                    method=m,
                    value=np.sort(v[col]),
                    fraction=np.arange(1, size + 1) / size,
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def new_plots(h, results, labels):
    from story import fig, teal, ink

    data = ecdf(h, "abs_yaw_deg")
    f, ax = fig()
    for m, v in data.groupby("method"):
        ax.step(v.value, v.fraction, where="post", label=labels[m], lw=2)
    ax.axvline(5, color=ink, ls=":", lw=1)
    ax.set(
        xlabel="Final absolute yaw error vs own T0 (degrees)",
        ylabel="Cumulative fraction of starts",
        ylim=(0, 1.02),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    yield (
        "yaw_cdf",
        f,
        data,
        "At each angle, the curve gives the fraction of starts within that yaw error. The dotted 5° tolerance is one component of strict recovery.",
    )
    data = results["local_results"][["method", "median_ms", "plane", "starts"]].copy()
    data["recovery"] = data.plane / data.starts
    f, ax = fig()
    ax.scatter(data.median_ms, data.recovery, color=teal, s=70)
    for row in data.itertuples():
        ax.annotate(
            labels[row.method],
            (row.median_ms, row.recovery),
            xytext=(6, 5),
            textcoords="offset points",
        )
    ax.set(
        xlabel="Median solver time per start (ms)",
        ylabel="Strict recovery vs common plane T0",
        ylim=(0, 0.64),
        xlim=(0, data.median_ms.max() * 1.28),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    yield (
        "runtime_recovery",
        f,
        data,
        "Each point represents one method on identical starts. VGICP has the shortest median call. GICP approaches plane ICP recovery at a lower median call time.",
    )
    data = results["failed_start_rescue"].query("offset=='All'").copy()
    mat = data.pivot(index="local", columns="coarse", values="rescue_fraction")
    f, ax = fig()
    im = ax.imshow(
        mat, aspect="auto", cmap="BuGn", vmin=0, vmax=max(0.01, mat.max().max())
    )
    for i, j in np.ndindex(mat.shape):
        val = mat.iloc[i, j]
        ax.text(
            j,
            i,
            f"{val:.1%}",
            ha="center",
            va="center",
            color="white" if val > mat.max().max() * 0.65 else ink,
        )
    ax.set(
        yticks=range(len(mat)),
        yticklabels=[labels[x] for x in mat.index],
        xticks=range(len(mat.columns)),
        xticklabels=[labels[x] for x in mat.columns],
        ylabel="Local method",
    )
    ax.tick_params(axis="x", rotation=25, labelsize=9)
    yield (
        "rescue_starts",
        f,
        data,
        "Cell values count failed local starts at sites with a successful fixed coarse decision, divided by all misses of that local method. The table also gives the combined upper bound.",
    )
