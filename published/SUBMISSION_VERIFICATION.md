# Final submission verification · 9 December 2026

**The saved results are reproducible on the study workstation. No repeat of the main experiments is indicated.** Final submission still requires the report, attribution and authorized data access. The evidence supports conditional recovery on a previously studied route. Neither independent geography nor surveyed absolute accuracy was demonstrated.

Base Git commit `asafbigel/lidar-registration-sensitivity@f9e74a4b9ce79532d368fc2affb97c1f3bd93bd2`. The separate verified ZIP includes the December review/export tools, settings and a new Plus launcher and guide. These additions are outside that commit. Original experiments and repository remain unchanged.

## Evidence

Paths below are relative to the project workspace or the extracted audit. Local evidence lives under `submission_review_20261209/final_check/` and `final_verification_20261209/audit/`.

|Check|Verified outcome|
|---|---|
|Archives|Under `submission_audit_20261208/delivery/`, both core.zip and main.zip matched published local hashes. Every SHA256.json entry matched, 2,224 and 72,470 respectively. Core suffices. See verification.txt.|
|Inputs|Under extracted `study/final_evaluation/course_extension_20261125/`, both contain sites.json, schedule.json, inputs, labels, local, global and control. Each includes 56 prepared pairs, 72 local files and historical dependencies under study/outputs/study_20_locations_20261102/locations.json and the November 16 pipeline's tables/original_vs_improved.csv. All 157 original frozen file hashes matched locally. Six settings checked against freeze.json.|
|Integrity|integrity.json records 24,752 counted items in five categories and zero technical failures. These are heterogeneous checks. The 15 FPFH no-solution decisions across settings remain scientific misses.|
|Frames and repeats|frame_audit.json has 56/56 pairs within both recorded bounds, zero failures. serial_check/repeatability.json has 32/32 agreements, zero failures. Of these, 28 returned identical matrices and four agreed on no pose. All 16 global statuses matched.|
|Pytest|Reused current extracted tests.log after checking identical source and tests. **27 passed, 0 failed, 0 skipped**, 14 warnings. Includes three attention equivalence cases (chunks 1, 7, 64) and the training/gradient guard.|
|Replay|Rechecked each saved replay output against archive hashes, current originals and final_check/replay. **35 CSV + 2 PNG + 2 JSON matched byte for byte**. No differences to explain. See replay.csv and final_check/replay.log.|
|Baseline CLI|All three plans verified input hashes for 01433. Synthetic local CLI produced 276 finite outputs including zeros. Archived real local repeats cover four sites. Previous 01433 FPFH CLI coarse and refined matrices matched exactly. Its unsuccessful recovery was reproduced.|
|Geo and Plus|The unchanged Geo worker and pinned weights match historical evidence. Four archived Geo repeats matched coarse and final matrices exactly (geo_repeats.csv). No fresh end-to-end Geo CLI inference was verified. CUDA was unavailable in this verification environment. Plus plans passed input checks. PLUS.md explains fresh execution including normalized_native. Its new launcher redirects historical configuration paths and has only been tested in planning mode.|
|VGICP|All 540 nonzero matrices matched exactly across gates 1.5, 3 and 6 m. The installed 1.0.0 synthetic probe rejected all 125 matches at 0.05 m and accepted all 125 at each study gate. The gate works after same-cell lookup. The 0.5 m cell diagonal is only 0.866 m. See gate_probe.py and gate_probe.txt.|
|Report assets|The audit includes all 39 replay artifacts, additional diagnostics, heatmaps, cost and overlap, and five archived outcome examples in figures/examples.png. See REPORT_ASSETS.md. The restricted point-cloud illustration remains local.|

## Excluding calibration scan 02616

Both Plus paths retain seven plane-reference recoveries, changing 7/30 to 7/29. Against georeferencing the reduced counts are Geo Plus 7/29 and FPFH Plus 6/29. On the shared local sample, removing one site leaves 1,276 starts per method at 19 sites. Plane-reference counts are Plane 671, GICP 664, ICP 500 and VGICP 242. The ranking persists for own and plane references. Against georeferencing Plane and GICP tie at 627 each. Exclusion does not undo shared calibration or prior survey exposure. See local_sensitivity.csv and global_sensitivity.csv.

## Reproduction

Use Python 3.12. In the extracted audit run `python check_evidence.py` with pandas to verify included evidence without sensor data. For full replay, extract a trusted core archive separately. From the submitted code directory use a new output path.

```bash
export LIDAR_ARCHIVE="/path/to/extracted/core"
export PYTHONPATH="$PWD/study/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install -r requirements-replay.txt
python replay.py ../new-replay
python review.py "$LIDAR_ARCHIVE/study/final_evaluation/course_extension_20261125" ../new-review
# For full tests install study[dev], PyTorch and the pinned checkout per README.
python -m pytest -q study/tests
python run_baselines.py --arm local --scan 01433
python run_baselines.py --arm fpfh --scan 01433
python run_baselines.py --arm geo --scan 01433
```

The last three commands plan only. README.md and PLUS.md document explicit execution, model paths and prerequisites. No main experiment, training, integrity job or current pytest suite was repeated.

## Release limits

The code ZIP contains source, settings, dependency lists, build patch and documentation. Screening found no bundled observations, credentials, weights, internal logs or workstation home paths. Confirm authorship and redistribution rights for inherited code and figures before submission. Keep the audit private because it includes derived site results. Full replay requires authorized inputs. It uses local files without a workstation service. Raw preparation has additional historical dependencies. A clean-machine install and fresh GPU execution remain unverified. Finish and check report.pdf before assembling the course ZIP.
