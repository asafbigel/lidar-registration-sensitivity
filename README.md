# Initial-Pose Sensitivity in Classical and Learned Ground-to-Airborne LiDAR Registration

Research project for Deep Learning for 3D Computer Vision, Hebrew University of Jerusalem.

## Course research report

[Read the PDF](published/report.pdf) · [Download the scrolling HTML report](https://github.com/asafbigel/lidar-registration-sensitivity/raw/refs/heads/main/published/munich.html) · [Download figures and tables](https://github.com/asafbigel/lidar-registration-sensitivity/raw/refs/heads/main/published/course/report_assets.zip)

The December 14 report compares point ICP, point-to-plane ICP, GICP and VGICP. It covers local recovery, coarse proposals, potential rescue of failed starts, runtime and parameter sensitivity. The appendix includes paired comparisons, uncertainty, convergence, calibration sensitivity and site-level results. Open the downloaded HTML file in a browser to scroll through the figures or download all 90 CSV tables.

The [writing assets](published/course/report_assets.zip) contain 25 figures in vector PDF, SVG and 300 dpi PNG with plotting CSVs and captions, plus 12 tables in CSV, Markdown and LaTeX. The manifest records each file’s sample, reference, units and checksum. Three additional point-cloud illustrations and their associated measurements require authorized access to the prepared scans and poses.

After [installing the reporting dependencies](reporting/README.md#setup-on-a-new-computer), run `python reporting/build.py --out ../course-report` from the repository root. The builder reads [frozen results](published/course/input.zip) and generates the report without running registration. See the [verification record](published/course/VERIFICATION.md). The [optional fifth method](NDT.md) requires the explicit extension flag and separate data.

## Results



**Point-to-plane ICP and GICP recovered about half of the matched starts.** With no injected yaw error, point-to-plane ICP recovered 54 of 60 starts at a 5 m offset, 15 of 60 at 10 m and none at 20 m. Both multi-proposal pipelines recovered **7 of 30 eligible sites**, with only three successes in common.

The Munich study covers 32 sites, 8,624 nonzero local trials in the primary setting and 19,424 across all settings. Recovery requires **3D translation error below 1 m and absolute yaw error below 5°**. Local rates count perturbed starts. Coarse registration counts each fixed scan and map pair once.

### Local recovery on the same starts

All four reference poses passed screening at 20 sites. Each method faced the same **1,344 starts** there. The shared plane column uses one point-to-plane reference per site. The own column measures return to each method’s zero-perturbation pose. Georeference measures agreement with the supplied map alignment. Independent survey accuracy remains unknown.

| Method | Shared plane | Own | Georeference | Own and converged |
|---|---:|---:|---:|---:|
| Point ICP | 523 (38.9%) | 519 | 481 | 246 |
| Point-to-plane ICP | 700 (52.1%) | 700 | 656 | 623 |
| GICP | 692 (51.5%) | 692 | 655 | 684 |
| VGICP | 247 (18.4%) | 252 | 223 | 182 |

The plane-reference difference between point-to-plane ICP and GICP was eight starts, or 0.6 percentage points. An illustrative 95% paired bootstrap interval across six spatial blocks spans −4.9 to +4.6 percentage points. The ordering is uncertain.

![Recovery by initial translation and yaw for all four local methods](published/figures/grid.png)

Darker cells indicate higher recovery. The blank origin supplies the reference and is excluded. A measured zero means every tested start in that cell missed.

<details>
<summary>Translation-only curves and solver diagnostics</summary>

![Recovery as horizontal offset increases with yaw held fixed](published/figures/distance.png)

- **ICP convergence.** Of 519 returns to the method’s own reference, 246 also met the solver stopping criterion. The other 273 reached the last allowed iteration.
- **VGICP search.** With 0.5 m voxels, the implementation searches the containing cell. Its diagonal is below 0.87 m. All three correspondence gates exceed that distance. The 540 matched final poses were identical at 1.5, 3 and 6 m. Changing voxel size also changes sampling and can move the reference.

</details>

### Coarse initialization and refinement

Thirty sites passed the plane-reference screen. The table reports final outcomes after refinement. Missing solutions and rejected poses count as misses. Time is the median descriptor plus solver time per eligible pair, excluding pair preparation.

| Pipeline | Accepted poses | Shared plane | Georeference | Median seconds |
|---|---:|---:|---:|---:|
| FPFH + RANSAC | 23 | 0/30 | 0/30 | 3.24 |
| GeoTransformer native | 30 | 0/30 | 0/30 | 7.11 |
| Normalized native | 30 | 3/30 | 3/30 | 4.88 |
| FPFH Plus | 13 | 7/30 | 6/30 | 8.18 |
| GeoTransformer Plus | 12 | 7/30 | 7/30 | 8.38 |

![Recovered sites, accepted misses and decisions without an accepted pose](published/figures/decisions.png)

- **Native estimation.** GeoTransformer uses KITTI weights, a memory adapter and the upstream Local-to-Global Registration estimator. Normalized native changes the input frame and scale while retaining that estimator. Both paths apply one plane ICP refinement.
- **Matched search budget.** Each Plus pipeline refines 32 candidates per eligible site, or 960 refinements in total, with the same ambiguity rule. Features, sampling weights and actual compute differ. Each method recovered four sites the other missed. The results do not establish a learned advantage.
- **Shuffled matches.** Geo Plus recovered 3/8 sites with intact correspondences and 2/8 after one target permutation. The control retains network-selected points and geometric search. It cannot isolate the network’s causal contribution.

### Scope and sensitivity

All 32 sites come from a previously analysed route. The earlier scanner survey labelled 29 as spatial buffers and three as test. All had prior scanner-1 scoring. Nearby sites share map geometry, so repeated starts provide limited evidence about transfer to a new region.

Excluding scan `02616`, which contributed to elevation calibration, leaves both Plus methods at **7/29** against the plane reference. The local ordering under that reference persists. Against georeferencing, point-to-plane ICP and GICP tie at 627 of 1,276 remaining matched starts.

### Verification and files

The archived replay reproduced **35 CSV tables, two figures and two JSON files byte for byte**. The recorded test run passed 27 tests with zero failures or skips. See the [verification record](published/SUBMISSION_VERIFICATION.md) for versions, commands and remaining checks.

- [December 9 archive](https://github.com/asafbigel/lidar-registration-sensitivity/releases/tag/reports-20261209) contains the tables, transformations, audit, portable source and checksums.
- [Earlier results release](https://github.com/asafbigel/lidar-registration-sensitivity/releases/tag/research-results-20261209) preserves the previous snapshot.

The public report uses the derived tables from the December 9 archive. Full pose replay requires the separately authorized archive. Raw clouds, restricted scene overlays, workstation logs, credentials and weights are excluded. Fresh GPU execution and installation on another machine remain unverified.

## Experiment

Each observation combines two TUM-MLS-2016 scanners at one scan ID. The reference is a Bavarian airborne LiDAR mosaic. Across 32 locations, the target crop is fixed using an earlier position prior. The local experiment crosses horizontal displacements of 0, 2, 5, 10 and 20 metres with yaw magnitudes of 0, 2, 5, 10 and 20 degrees. Duplicate starts are removed. The comparison uses point ICP, plane ICP, GICP and VGICP. Open3D FPFH/RANSAC and KITTI-pretrained GeoTransformer supply coarse poses for plane ICP refinement.

Recovery means translation below 1 metre and absolute yaw below 5 degrees relative to an eligible optimizer reference. The georeference is a separate comparison. Starts within a location share geometry. A fixed-pair coarse prediction counts once. Report the original LGR estimator, memory adapter and optional gravity-constrained solver separately.

## Prepare TUM data and inspect the initial pose

The [preparation guide](study/map/README.md) covers public downloads, two-scanner fusion, aerial reconstruction, vertical calibration, cropping, sampling, controlled translation and yaw, and CloudCompare layers. The public sample supports a 30-pair demonstration. A separate path checks the original 32 sites against an authorized archive.

## Test without research data

Use Python 3.12 on Linux. Run from the repository root.

```bash
python3.12 -m venv study/.venv
source study/.venv/bin/activate
python -m pip install -e 'study[dev]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q study/tests
```

The synthetic tests cover transform order, thresholds, paired preparation, shared sampling and local recovery. Four attention tests require PyTorch and the pinned GeoTransformer checkout. Set LIDAR_RUNTIME to the directory containing third_party/GeoTransformer if it is outside study. The full workstation package pins are in requirements-lock.txt.

## Reproduce the archived tables and figures

The authorized research archive is distributed separately. Extract core.zip or main.zip locally. Set LIDAR_ARCHIVE to the extracted directory containing SHA256.json and study/. Keep that directory separate from this checkout. Use only a trusted archive. Its checksums detect changes but do not authenticate the sender.

```bash
export LIDAR_ARCHIVE="/path/to/extracted/core"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python replay.py ../replayed
```

This CPU path verifies the archive and uses this checkout's analysis code. It copies the required data into a new directory, relocates descriptor paths and compares 35 tables, two figures and two JSON outputs with the archived originals. Rendering and floating-point differences may depend on the environment. For analysis alone, requirements-replay.txt lists the primary dependencies. Use a new output path on each invocation.

## Run registration on prepared pairs

Without --execute the runner checks inputs and prints the plan. Use a fresh directory for each actual run. The optional --all-settings flag includes scheduled gate, voxel, point-cap and crop-prior variants. The default runs the primary condition.

```bash
python run_baselines.py --arm local --all-settings
python run_baselines.py --arm local --scan 01433 --execute ../local-01433
python run_baselines.py --arm fpfh --scan 01433 --execute ../fpfh-01433
```

For learned inference, review study/scripts/setup_learned.sh first. It installs dependencies in study/.venv, fetches the pinned upstream checkout and checkpoint, verifies the weight hash and builds native operators. A compatible CUDA environment, Git and a C++ compiler are required.

```bash
bash study/scripts/setup_learned.sh
python run_baselines.py --arm geo --scan 01433 \
  --repository study/third_party/GeoTransformer \
  --checkpoint study/weights/geotransformer-kitti.pth.tar \
  --execute ../geo-01433
```

Each fresh run records its own outputs and failures. The replay command evaluates the archived study. It does not merge new runs into historical results. Open3D may fall back to unfiltered correspondences when too few mutual matches survive. Preserve warnings alongside the outputs.

## Source map and limits

- [Experiment scripts](study/final_evaluation/course_extension_20261125) cover site selection, preparation, the local grid, global estimators, integrity checks and analysis.
- [Registration library](study/src/lidar_study) implements adapters, geometry, metrics and data handling.
- [Earlier solver experiments](study/analysis) and the November pipeline support the custom comparison. Historical scripts assume the original study layout and additional manifests. Run them only in separate working copies.
- [Public reconstruction](study/map/README.md) has a standalone CPU environment. Historical audits require the authorized assets and calibration records. LIDAR_DATA points to aligned data, LIDAR_PF to the earlier survey workspace and LIDAR_RUNTIME to the registration runtime. LIDAR_PROPOSAL is used only by the earlier study driver.
- summarize.py regenerates additional summaries from local.csv and coarse.csv in a working copy of the archive's audit directory.
- [Attribution and data access](THIRD_PARTY.md) describes external dependencies.

The source tree includes selected rendered results. The release carries derived tables separately. Full replay requires the separate archive. The original data preparation and optional historical extensions have additional dependencies. No clean-machine or cross-GPU equivalence is claimed.

## December verification

Use the extracted authorized core archive as documented above. The next two CPU tools read saved poses. Each creates a new output directory. Run with assertions enabled, using requirements-replay.txt.

```bash
E="$LIDAR_ARCHIVE/study/final_evaluation/course_extension_20261125"
python export_tables.py "$E" ../supplementary
python review.py "$E" ../diagnostics
```

The export produces local, coarse, degradation, matched_sensitivity and rescue CSV files. Sort by keys before comparing across filesystems. Review checks final matrices and success counts, compares references, and draws matched heatmaps. Only use self_T0 on eligible rows and plane_T0 on plane-eligible rows for inferential summaries. All-site rows diagnose selection. A missing final decision counts as a failed recovery. The zero start is excluded.

Configuration is executable in study/final_evaluation/course_extension_20261125/common.py and study/src/lidar_study/approved_study.py. The frozen selection, schedule, inputs, labels, logs and decisions live in the restricted archive. Preserve their hashes. Use clean directories because historical runners may reuse existing outputs. Use replay.py for relocation. Do not execute historical drivers against the archive in place. The survey and raw mapping pipeline have additional local prerequisites. The tested scope is CPU replay and one prepared FPFH pair on the study workstation. No fresh GPU or clean machine replication is claimed.

The path-free configs/settings.json snapshot documents the six settings. The drivers read Python configuration. Site selection, per-site prior, perturbation seed offset and additional Plus parameters live in select_sites.py, prepare.py, local_grid.py and analysis/*/consensus.py. For exact historic membership use the authorized sites.json and schedule.json. The snapshot is descriptive. Native labels refer to the pose estimator with the documented adapter. The review and export scripts were added during the audit.

## Composite arms

See [PLUS.md](PLUS.md) for FPFH Plus, GeoTransformer Plus and Normalized Native. The final verification copy adds run_plus.py and this guide outside the base Git commit.
