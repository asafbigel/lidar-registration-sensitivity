# PCL NDT extension

The December extension keeps the November four-method evaluation frozen. The separate, locally archived extension report covers 25,360 nonzero local trials, including 10,780 primary trials. Global results are unchanged. Base revision c90950f9017a37619621cdea324723f987e1f784 predates this extension.

## What changed

The historical three_way_ndt_20261123 and predator_breadth_20261123 runs used the PCL CPU optimiser through a station wrapper with an environment-specific binary path and unclear redistribution rights. The new C++ bridge calls the same public PCL implementation. It contains no replacement optimiser. Earlier map frames, short budgets and initializers do not supply matched trials for this experiment.

* LocalRegistration.align accepts ndt. Historical four-method defaults remain available without PCL. The target grid is reused within a pair. The original crop coordinates are already local. The bridge applies the float pose increment to the double start, retaining both the raw and returned pose.
* The primary run uses the archived source, target and exact matrices for all four methods, with 0.5 m cloud sampling, a 20,000 point cap per cloud and 50 iterations. NDT distribution cells are 3 m. Maximum line-search step is 10. PCL uses transformation epsilon 1e-6 in the squared translation stopping test and half epsilon as the minimum line-search step. Other PCL 1.14.0 settings retain their defaults. No ICP correspondence gate is passed.
* Each setting solves its own T0 from the supplied G once per site. Zero is excluded. Strict recovery requires translation below 1 m and absolute yaw below 5 degrees. All returned nonzero trials count, even when the solver misses its stopping criterion. The stored PCL stop flag can include exhausted budgets. The study flag requires positive support, fewer than 50 iterations and the PCL flag. Of 5,936 trials, 5,839 met this rule, 85 reached the cap with support and 12 lacked support.
* Screening uses convergence, at least 100 inliers, overlap at least 0.10, shift at most 2 m and 5 degrees, and Hessian condition at most 1e12. NDT inliers count source points within 1 m of a target neighbour. Its score Hessian and solver flag have method-specific meanings. Residuals, directional overlaps at 0.5/1/2 m and error thresholds use the study routines.
* NDT retained 29/32 references. Only 02634 left the original intersection. The other two flagged sites were 01388 and 03659. Dropping calibration scan 02616 leaves 330/1,208 for NDT and preserves the ordering. Across all 32 sites NDT agrees with G on 318/2,156 starts. Shared geometry, prior scoring and repeated starts limit generalization.
* Median warm NDT alignment was 218.85 ms on the paired subset, with a 570.40 ms 90th percentile. Timing covers PCL align. Target setup is shared, diagnostics and common preprocessing are separate. Twelve concurrent workers ran the extension at one thread each. Historical timing came from separate runs.
* The scheduled eight-site sensitivity subset varies one factor at a time. Common input changes are 1 m sampling, 10,000 points or a 10 m crop-prior displacement. NDT changes are 2 or 4 m cells, step 1 or epsilon 1e-4. Each contrast intersects eligible sites and identical start IDs. The fixed reference column compares in G-relative coordinates across crop origins. At 4 m, own recovery rises from 147 to 209 of 540, with 189 against fixed T0. The original 3 m choice remains primary.
* In the combined tables, common selects the five-way primary comparison. common_four retains historical masks. Use matched_sensitivity for variant comparisons, including contrasts unavailable to other methods. Never infer a zero from an untested combination.

## Build and test

Use Python 3.12 on Ubuntu 24.04 with a C++17 compiler, CMake, libpcl-dev 1.14, libeigen3-dev, Boost and libflann-dev. Install dependencies in your own environment. The library is optional for reading or rebuilding reports.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements-ndt.txt
cmake -S study/native/ndt -B study/native/ndt/build -DCMAKE_BUILD_TYPE=Release
cmake --build study/native/ndt/build -j1
export PYTHONPATH="$PWD/study/src"
export LIDAR_NDT_LIBRARY="$PWD/study/native/ndt/build/libregistration_ndt.so"
test -f "$LIDAR_NDT_LIBRARY"
python -m pytest -q study/tests/test_ndt.py study/tests/test_geometry.py
```

Check that no native tests skipped. The synthetic fixture compares poses, scores, iterations and status against nine station cases. Different compiler or PCL versions can change floating point paths.

## Rebuild without registration

Set PRIVATE to the extracted private results directory. For PDF install Node, run npm install --prefix reporting and install Chromium with reporting/node_modules/.bin/playwright install chromium. Alternatively append --html-only to the build command. Use a fresh destination each time.

```sh
python reporting/build.py "$PRIVATE/report" --include-ndt --out ../rebuilt-five
python reporting/tests/check_pdf.py ../rebuilt-five
```

To validate poses and rebuild the join, set LIDAR_ARCHIVE to an authorized extracted core or main archive. FOUR is the original Munich report input directory with dataset.json and tables, also included privately. The original reporting/from_core.py can prepare it from the archive. No optimizer is called by the following commands.

```sh
E="$LIDAR_ARCHIVE/study/final_evaluation/course_extension_20261125"
python verify_ndt.py "$E" "$PRIVATE/runs"
python add_ndt_results.py "$E" "$FOUR" "$PRIVATE/runs" ../joined --public "$PRIVATE/public_ndt.json"
python reporting/build.py ../joined --include-ndt --out ../joined-report
```

## Only when NDT results are missing

Use a new output outside the archive. The first command plans without executing. Append --execute --workers 1 only to produce missing NDT results. A matching interrupted plan can resume. The driver rejects different source, library or input hashes. The archived config_at_run.py has the exact original field order. The current config moves the three optional fields last to preserve positional compatibility. Named values and metrics are identical. Never overwrite the archived plan. For a single primary pair the baseline command also plans by default and accepts --execute NEW_DIRECTORY.

```sh
python ndt_extension.py "$E" ../new-ndt
python run_baselines.py --arm ndt --scan 02634
```

## Three-second public route

The [TUM preparation guide](study/map/README.md) builds the aligned aerial PLY and downloads the ZIP used here. The submap below follows a separate protocol.

Use either a historical prepared directory or the [Fraunhofer sample](https://obj-web.iosb.fraunhofer.de/content/3d-sensordaten/testdaten/tum-mls-2016/mls1tumcc3sec.zip) and a separately supplied aligned aerial PLY. Raw import additionally needs open3d==0.19.0. Add --prepare-only to check preparation without alignment. Each invocation requires fresh output.

```sh
python public_ndt.py --prepared "$PUBLIC_PREPARED" --out ../public-prepared
python public_ndt.py --zip "$MLS_ZIP" --aerial "$AERIAL_PLY" --out ../public-raw
```

The 30 scan IDs supply one five-metre submap centred on 04075. Its three nonzero starts all recovered against its own reference. The fourth start supplies T0. The historical public run has three baseline methods. This smoke check stays outside the five-way study.

## Verification on 10 December 2026

* The independent build used unpacked Ubuntu development headers, system PCL 1.14.0 runtime libraries and a fresh Python environment without system packages. The library SHA-256 matched the experiment build. Dynamic linking resolved without private libraries. This is same-host verification. No second machine or fresh GPU execution was tested.
* The focused suite passed 20 tests with zero failures or skips. All 88 references and 5,936 nonzero poses passed metric replay. The four historical optimisers were never rerun. Raw public preparation reproduced source, target and origin exactly. The public starts matched the three archived methods.
* The original four-method HTML rebuilt byte for byte. The extension has 24 figure chapters and 26 PDF pages. Desktop, mobile, tablet and reduced-motion browser checks passed. Site-level reports and raw poses are private. No sensor clouds, weights or prebuilt libraries are included.

Check both stored cohorts and the historical rows with `python reporting/tests/check_ndt_archive.py "$FOUR" "$PRIVATE/report"`. The private bundle uses `four/` for FOUR and `runs/local/` for raw NDT matrices. The code-only ZIP omits published reports. Open the companion private bundle for those artifacts.
