# Initial-Pose Sensitivity in Classical and Learned Ground-to-Airborne LiDAR Registration

## Read the results

[View the 23-page PDF](published/report.pdf) · [Download the interactive HTML](https://github.com/asafbigel/lidar-registration-sensitivity/releases/download/reports-20261209/munich.html) · [All release files](https://github.com/asafbigel/lidar-registration-sensitivity/releases/tag/reports-20261209)

Sign in to GitHub, download the HTML and open it locally. It works offline. The 21 chapters include charts, underlying tables and CSV downloads. The PDF is a results report. The [verification record](published/SUBMISSION_VERIFICATION.md) documents the earlier audited revision and its limitations.

For a single download choose **munich_report_bundle.zip**. It includes the reporting code, prepared results and rendered report. See [reporting setup and dataset switching](reporting/README.md) for one-command builds. The [earlier release](https://github.com/asafbigel/lidar-registration-sensitivity/releases/tag/research-results-20261209) remains available.

Keep site-level material private. Raw clouds, restricted scene overlays, workstation logs, credentials, weights and the authorized replay archive are excluded. Rebuilding the report from the supplied tables works without the original workstation. Replaying archived poses requires separate data access. Fresh GPU execution and installation on another machine remain unverified.


Research code for Deep Learning for 3D Computer Vision, Hebrew University of Jerusalem.

How far can a local registration method move from an initial guess and still recover its reference pose? Can classical or learned coarse registration rescue failed starts? This repository contains the Munich experiment, its evaluation code, and selected earlier implementations used by the custom solver.

## Experiment

Each observation combines two TUM-MLS-2016 scanners at one scan ID. The reference is a Bavarian airborne LiDAR mosaic. Across 32 locations, the target crop is fixed using an earlier position prior. The local experiment crosses horizontal displacements of 0, 2, 5, 10 and 20 metres with yaw magnitudes of 0, 2, 5, 10 and 20 degrees. Duplicate starts are removed. The comparison uses point ICP, plane ICP, GICP and VGICP. Open3D FPFH/RANSAC and KITTI-pretrained GeoTransformer supply coarse poses for plane ICP refinement.

Recovery means translation below 1 metre and absolute yaw below 5 degrees relative to an eligible optimizer reference. The georeference is a separate comparison. Starts within a location share geometry. A fixed-pair coarse prediction counts once. Report the original LGR estimator, memory adapter and optional gravity-constrained solver separately.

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
- [Map reconstruction](study/map) requires authorized mapping assets, geodetic grids and calibration metadata. Use the separate reconstruction requirements. LIDAR_DATA points to aligned data, LIDAR_PF to the earlier survey workspace and LIDAR_RUNTIME to the registration runtime. LIDAR_PROPOSAL is used only by the earlier study driver.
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
