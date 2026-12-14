"""Methodology for the archived November 25 Munich course protocol."""

import pandas as pd
from matplotlib.patches import Circle
from story import fig, ink, teal, orange


def crop_figure(out):
    sample = pd.read_csv(out / "tables/site_map.csv", dtype={"scan": str}).iloc[0]
    cx, cy = sample.prior_east - sample.east, sample.prior_north - sample.north
    f, ax = fig()
    ax.add_patch(Circle((cx, cy), 80, fc="#e2f0ed", ec=teal, lw=2))
    ax.plot([0, 20], [0, 0], ls=":", color=ink)
    ax.scatter([0], [0], c=ink, zorder=3)
    ax.scatter([cx], [cy], c=teal, marker="+", s=170)
    ax.scatter([20], [0], c=orange, marker="D", zorder=3)
    for title, xy, offset in [
        ("Supplied scan pose G", (0, 0), (-73, -22)),
        ("Prior = crop center", (cx, cy), (7, 8)),
        ("Example start", (20, 0), (6, -13)),
    ]:
        ax.annotate(title, xy, xytext=offset, textcoords="offset points", fontsize=10)
    ax.annotate("", (33, 5), (20, 0), arrowprops=dict(arrowstyle="->", color=orange))
    ax.text(cx, cy + 65, "80 m crop radius", ha="center")
    ax.set(
        aspect="equal",
        xlim=(cx - 90, cx + 90),
        ylim=(cy - 90, cy + 90),
        xlabel="East from supplied scan position (m)",
        ylabel="North from supplied scan position (m)",
    )
    frame = pd.DataFrame(
        {
            "point": [
                "Supplied scan",
                "Rounded prior / crop center",
                "Illustrative start",
            ],
            "east_m": [0, cx, 20],
            "north_m": [0, cy, 0],
        }
    )
    return f, frame, sample.scan


PARAMETERS = [
    (
        "Ground scan range",
        "m",
        "60",
        "—",
        "Remove nonfinite returns and points beyond range in each scanner.",
    ),
    (
        "Prior and crop",
        "frames, m",
        "50 frames back, rounded to 10 m. Radius 80 m",
        "Extra 10 m horizontal shift",
        "Earlier trajectory XY chooses the target disk. Its median height sets the vertical origin.",
    ),
    (
        "Sampling voxel edge",
        "m",
        "0.5",
        "1",
        "Use voxel centroids in each cloud. Also sets the VGICP target cell size and scales native FPFH search radii.",
    ),
    (
        "Points per cloud",
        "points",
        "20,000 maximum, 200 minimum",
        "10,000 maximum",
        "Apply the shared seeded cap separately to source and target. Seed 20261101.",
    ),
    (
        "Translation and yaw",
        "m, degrees",
        "0, 2, 5, 10, 20 on each axis",
        "Full cross",
        "Three seeded horizontal directions with signed yaw per site. Remove duplicate transforms and reserve zero for T0.",
    ),
    (
        "Correspondence gate",
        "m",
        "3",
        "1.5, 6",
        "Maximum separation for accepting a candidate match in the local solver.",
    ),
    (
        "Local optimization",
        "iterations, neighbors",
        "50, 20",
        "—",
        "One thread per alignment. Estimate normals and covariances using 20 neighbors.",
    ),
    (
        "Solver stopping update",
        "m, degrees",
        "≤0.001 and ≤0.1",
        "—",
        "small_gicp 1.0.0 tests the norms of the translation and rotation parts of the six-dimensional update.",
    ),
    (
        "Reference screening",
        "points, fraction",
        "≥100 inliers, ≥0.10 overlap",
        "—",
        "T0 must also converge, move ≤2 m and rotate ≤5° from G, with finite Hessian condition ≤10¹².",
    ),
    (
        "Success relative to reference",
        "m, degrees",
        "<1 and |yaw| <5",
        "<2 and |yaw| <10",
        "Translation is the 3D norm of the relative transform. The relaxed threshold is reported separately.",
    ),
    (
        "Directional overlap",
        "m",
        "1",
        "0.5, 2",
        "Fraction of transformed source points whose closest prepared target point lies within the radius.",
    ),
]

PIPELINES = [
    (
        "FPFH native",
        "Open3D, 33-D FPFH. Mutual-filter option enabled",
        "3-point rigid RANSAC, ≤50,000 iterations, confidence 0.999",
        "One point-to-plane ICP refinement if a pose is returned",
        "≥3 RANSAC correspondences, no ambiguity gate",
        "CPU",
    ),
    (
        "GeoTransformer native",
        "KITTI pretrained, coarse-to-fine learned correspondences on metric inputs",
        "Native Local-to-Global Registration (LGR), one pose",
        "One point-to-plane ICP refinement",
        "Returned native pose, no ambiguity gate",
        "GPU model / CPU ICP",
    ),
    (
        "Normalized native",
        "Same weights. Center clouds, orient source using horizontal PCA and its third moment, add 90° yaw, scale both by 0.5",
        "Native LGR, undo scale and frame changes",
        "One point-to-plane ICP refinement",
        "Returned native pose, no ambiguity gate",
        "GPU model / CPU ICP",
    ),
    (
        "FPFH Plus",
        "FPFH, 4 m normals / 10 m features. One-way nearest descriptor, uniform weights",
        "Known vertical, yaw + translation from sampled pairs",
        "Up to 32 plane ICP calls",
        "Distinct-mode margin ≥10%, or a single mode",
        "CPU",
    ),
    (
        "GeoTransformer Plus",
        "Learned matches and scores from the normalized forward pass",
        "Same gravity-constrained proposal solver and budget",
        "Up to 32 plane ICP calls",
        "Same distinct-mode margin",
        "GPU model / CPU solver",
    ),
]
SENSITIVITY = [
    (
        "Point limit",
        "20,000 → 10,000 per cloud",
        "Reduces the points available for normal estimation, matching and T0.",
    ),
    (
        "Correspondence gate",
        "3 → 1.5 or 6 m",
        "Changes which candidate neighbors can contribute to the solver and T0. VGICP searches the containing voxel in this build. At 0.5 m its diagonal is 0.87 m, below all three gates. The 540 matched final matrices agree across gates.",
    ),
    (
        "Sampling voxel",
        "0.5 → 1 m",
        "Changes the sampled geometry, normals and T0. For VGICP it also changes the target covariance grid.",
    ),
    (
        "Crop-center displacement",
        "0 → 10 m extra",
        "Add a horizontal vector of exactly 10 m at a seeded random angle to the rounded prior. Rebuild the target crop and its coordinate origin, then recompute T0. The local start grid remains centered on G.",
    ),
]
