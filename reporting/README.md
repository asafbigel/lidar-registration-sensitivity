# Registration reports

Build an English scrolling HTML report, a landscape PDF, separate SVG and PNG figures, CSV tables, numerical summaries and SHA-256 checksums. The HTML embeds the charts and data tables. Open index.html directly, including offline. Scroll on a desktop to change the pinned figure. Use Contents, Static view or the ordinary inline layout on phones. The page respects reduced motion. Each chapter offers a data table and CSV download.

## Get the Munich tables

Run the following from reporting/ after setup, with GitHub CLI signed in to the private repository. This extracts the prepared results into a temporary folder. No sensor files or model weights are required.

```bash
work=$(mktemp -d)
gh release download reports-20261209 -R asafbigel/lidar-registration-sensitivity -p munich_report_bundle.zip -D "$work"
unzip -q "$work/munich_report_bundle.zip" 'datasets/munich/*' -d "$work"
./run.sh "$work/datasets/munich"
```

In this checkout the registration engine is in the repository root. The standalone release ZIP keeps it under engine/. For from_core.py choose a fresh workspace outside the repository.

## Existing results in one command

From this directory, after setup, select a dataset by changing the one directory argument.

```bash
./run.sh datasets/munich
./run.sh /path/to/another/prepared-results-directory
```

The private bundle includes the Munich inputs. The source-only bundle omits observations and results. Each output under reports/ can itself be used as a tables-mode input. A repeated default build gets a timestamped destination. Explicit --out paths must be new. Use --html-only to skip Chromium. If printing fails, the printed working directory retains the completed HTML. After repairing browser setup, run node print.cjs PATH or rebuild.

## Setup on a new computer

Use Python 3.12 and Node.js 22 or newer. For reports from tables the following is sufficient on a compatible Linux installation with Chromium system libraries.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm install
npx playwright install chromium
./run.sh datasets/munich
```

Set CHROMIUM_PATH to a compatible installed browser if needed. The generated HTML and PDF do not require these tools for viewing. REPORT_PYTHON overrides the interpreter. The workstation-specific here.sh is intentionally outside the portable bundles.

## New observations in one command after preparation

Install the registration dependencies once with the active environment.

```bash
python -m pip install -e './../study[dev]'
./run.sh /path/to/new-dataset --run-pairs
```

Only this explicit flag runs estimators. The directory must contain dataset.json and the listed NPZ files. Minimal example follows.

```json
{
  "name": "Route B",
  "mode": "pairs",
  "description": "Describe the sensor pair and map.",
  "protocol": "Describe preprocessing, prior and coordinate frame.",
  "limits": "Describe calibration, overlap and earlier exposure.",
  "arms": ["fpfh"],
  "pairs": [{"scan":"00001","file":"pair01.npz"}]
}
```

Each NPZ must contain finite source and target arrays with shape N by 3 in metres and G, a proper 4 by 4 source-to-target reference pose. Use unique five-digit numeric IDs. Prepare the source in the sensor frame and the target in a fixed local crop determined independently of the current evaluation pose. Keep axes, timing, calibration, units and any supplied gravity consistent. For study comparability use paired single observations, the documented 0.5 m sampling and a shared cap of 20,000 per cloud. The loader accepts 20–20,000 points per cloud. It does not crop, register coordinate systems or infer ground truth during import. Never put G in the solver feature arrays. For example, save prepared arrays with numpy.savez("pair01.npz", source=source, target=target, G=G).

All four local methods run on the original primary perturbation grid, with one reference per method and site. Optional global arms are fpfh, geo, fpfh_plus and geo_plus. The last also emits normalized_native. For either learned arm install the pinned runtime as documented in ../README.md, set GEO_REPO and GEO_WEIGHTS and use that Python environment via REPORT_PYTHON. CUDA is required. The new adapter has been exercised with synthetic local and FPFH inputs. GPU and fresh composite execution have not been validated here. The raw/ directory contains private inputs, labels and decisions. Keep it private.

New pair mode runs the primary condition only. The report template adapts to evidence. The same complete set of chapters requires equivalent supporting tables. Historical parameter sweeps, shuffled correspondence controls, prior maps, split labels and component timing cannot be inferred from a primary pair. Supply compatible tables to include those sections. Use exclude and exclusion_reason in dataset.json for a declared sensitivity analysis. At least one site must pass every local reference screen. If none passes the build stops and preserves raw outputs rather than publishing an invalid shared comparison. No heavy experiment starts in tables mode.

## Tables interface

Use mode tables and a tables/ subdirectory. Scan is read as text. Provide all four methods, shared nonzero starts and exactly one row per stage, scan, method and trial. Stage primary is reported. Additional stages are retained separately.

* local_trials.csv includes keys, translation, yaw, eligible, common, converged, success, relaxed, common_plane_success, translation_error_m, yaw_error_deg, solver_s and georef_overlap. Optional block enables spatial resampling. Include component errors and fit metrics for the quantile export.
* local_checks.csv repeats keys, common and converged, with boolean own, plane, G and valid. Use True or False. Valid denotes the plane reference screen.
* When global decisions exist, global_checks.csv includes stage, scan, method, valid, accepted, plane, G, calls, seconds and status. Each scheduled method needs one decision per primary site. Count null poses as misses. Supply before_after.csv for initial proposal comparisons.
* Optional reference_quality, site_map, network_calls, component_times, matched_sensitivity and shuffle CSVs enable corresponding chapters. Use the Munich files as schema examples. failure_examples.json identifies illustrative archived cases. Keep descriptions and auxiliary files specific to the selected dataset. Never copy Munich labels into another cohort.

The report checks keys, masks, thresholds and expected counts when supplied. It recalculates the main charts from trial-level data. Optional historical summaries are read as supplied. The narrative combines computed counts with dataset-specific protocol and limitation text. Inspect that text before publication. This output is a results report. A course paper also needs motivation, related work, attribution and discussion.

## Full historical reconstruction

With authorized extracted core or main inputs, install ../requirements-replay.txt into the active environment. Run the command below with a fresh workspace outside the archive. It verifies the archive, runs the existing CPU replay, exports supplemental tables and renders the report. No registration is performed.

```bash
python from_core.py /path/to/extracted/core /path/to/fresh-workspace
```

The original replay had already matched 39 artifacts. The new assembly step was tested on its saved replay, review and export outputs. The entire wrapper was not rerun against the raw archive. See ../README.md, ../PLUS.md and ../THIRD_PARTY.md for original methods, dependencies, rights and limitations.

## Checks

```bash
python -m unittest discover -s tests -v
python tests/fixture.py /tmp/new-synthetic-pairs
./run.sh /tmp/new-synthetic-pairs --run-pairs
python tests/check_pdf.py reports/munich
mkdir -p qa
node tests/browser.cjs reports/munich
```

The synthetic fixture is a software check only. The browser test uses the Munich chapters. It checks desktop scroll changes, small viewports, reduced motion, offline loading and static tables. The PDF check needs pdftotext. Compare SHA256SUMS using sha256sum -c from the report folder. Timing, PDF metadata and rendering may differ across hosts. The private bundle contains site-level results and is intended for authorized review.
