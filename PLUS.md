# Reproducing the composite arms

For a numerical replay without model inference use replay.py from README.md. It includes the two Plus paths, normalized_native, their ablations and rejections. Use the archived outputs when reporting the original study.

For optional fresh execution use a clean extraction, the study environment and a trusted extracted core or main archive. Set LIDAR_ARCHIVE to its root containing SHA256.json. Install the learned dependencies as in README.md for Geo only. Run from the code directory. First validate a plan.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python run_plus.py --arm fpfh_plus --scan 01433
python run_plus.py --arm geo_plus --scan 01433 \
  --repository study/third_party/GeoTransformer \
  --checkpoint study/weights/geotransformer-kitti.pth.tar
```

Append `--execute ../fresh-fpfh-plus` or `--execute ../fresh-geo-plus` only when a new run is intended. Use different unused directories for every invocation. GPU execution requires CUDA and the upstream extension. The helper imports the submitted original estimators and supplies runtime paths in place of the historical development run.json. It checks schedule and pair hashes. It does not train or evaluate against labels.

Use one invocation per scheduled scan and setting. Default primary. Optional --stage accepts the exact names from schedule.json. Gate-only variants first generate primary modes in the fresh tree and then reuse them. Scheduled Geo controls run on the sensitivity subset. Budget and seeds are in global_runs.py and consensus.py.

Read global/STAGE/SCAN/ARM/decision.json. The Geo Plus decision also contains normalized_native, using the same normalized inference with native LGR and one plane refinement. Read its result.coarse and result.transform. For Plus read result.quality.status and result.transform. A null transform remains a nonreturn even when outer status is ok. Compare decisions against the same archived scan and stage. Do not overwrite the archive or pool fresh results. The helper was checked in planning mode. Full fresh composite inference has not been certified.
