# From TUM-MLS-2016 to paired clouds and displaced initial poses

The public path starts with the three-second sample, four aerial tiles and a height grid. It produces 30 paired timestamps, a calibrated map, source/target inputs and initial transforms. It runs on CPU without a registration solver, weights or workstation-specific files.

**Scope.** The public sample covers IDs 04061–04090. None belongs to the 32-site evaluation. The sample lacks the 50-frame history required by the study. Its crop uses the first available scanner midpoint rounded to a 10 m grid. This is a preparation demonstration. The [frozen path](#replay-the-frozen-study) uses authorized files for the original evaluation inputs. Neither path estimates a new registration or measures accuracy.

## Public quick start

Use Linux, Python 3.12 and a local filesystem that supports hard links. Run from the repository root. Allow about 0.6 GB for the downloads and several GB for intermediate files and memory. Each output directory must be new. The download cache is reusable.

```bash
python3.12 -m venv ../tum-env
source ../tum-env/bin/activate
python -m pip install -r study/map/requirements-tum.txt
python study/map/test_tum.py
D=../tum-local
python study/map/fetch_tum.py "$D/inputs"
python study/map/build_tum.py "$D/inputs" "$D/data"
python study/map/tum_pairs.py "$D/data" "$D/demo" --scan 04078 --dx 5 --dy 0 --yaw-deg 10
python study/map/check_tum.py "$D/data" --pairs "$D/demo"
```

The downloader verifies size and SHA-256 before accepting a file. The [URL and checksum table](fetch_tum.py) pins the exact inputs. If a provider replaces a tile, retain the original version or obtain a matching authorized copy. A changed digest stops the run. The builder checks the inputs again and performs coordinate conversion offline. A completed build has a `manifest.json`. A completed pair run has a `run.json`. After an interruption, choose a new output directory.

For just the two mobile scanners, run these commands instead of the full build.

```bash
python study/map/fetch_tum.py "$D/inputs" --sample-only
python study/map/build_tum.py "$D/inputs" "$D/mls-only" --sample-only
python study/map/check_tum.py "$D/mls-only"
```

## Inspect with CloudCompare

Open the three PLYs below together, then toggle layers in the DB tree without moving the camera. The same files work if native BIN support differs.

```bash
V="$D/demo/view"
CloudCompare -O "$V/map.ply" -O "$V/nominal.ply" -O "$V/shifted.ply"
# Optional native scenes, tested with the English Linux CloudCompare 2.11.3 CLI
python study/map/compare_tum.py "$D/demo" "$D/scenes" --data "$D/data"
CloudCompare "$D/scenes/04078_shift.bin"
```

| Scene | How to inspect |
| --- | --- |
| `04078_shift.bin` | Gray map, turquoise georeferenced scan, orange displaced scan. Toggle the two scan layers from above. |
| `04078_sensors.bin` | Blue scanner 1 and green scanner 2 after each 60 m range filter. Cyan is the dense aligned map crop. Hide it to inspect the two scanners. |
| `04078_height.bin` | View from the side. Orange and cyan use identical map indices before and after the vertical correction. |
| `three_seconds.bin` | All finite returns from the 30 timestamps in two layers. This display concatenation is separate from the per-timestamp input pairs. |
| `04078_original_vs_rebuilt.bin` | Optional. Add `--original /path/to/TUM_ALIGNED_DATASET_PER_SCAN` to the packaging command. Alternate orange and turquoise layers. The full-resolution XYZ should coincide. |

Packaging reloads each BIN and verifies point counts from CLI logs. The display copies use common local east, north, up coordinates in metres. Avoid applying an additional global shift or ICP. Visual agreement checks placement only. The georeference has uncertainty.

## Reconstruction details

1. **Decode and fuse.** Read the two binary PCDs for each matching ID. Preserve original bytes and the provider README. Their XYZ already share the georeferenced local frame. Remove nonfinite XYZ, concatenate scanner 1 then 2 and keep the scanner ID. Applying VIEWPOINT again would transform the cloud twice. The fused PLY uses blue and green for provenance. The historical intensity field is NaN because these PCDs carry reflectance in `rgb`. Original fields remain in the PCDs.
2. **Build the aerial map.** Use the fixed historical 600 × 600 m footprint centred at (690957.948316324, 5336049.697307216) m in ETRS89 / UTM zone 32N. The original centre came from the full route. This constant permits the public rebuild. Include boundary points. Retain 7,392,357 returns. Group by floor(XYZ / 0.25 m) in projected coordinates, merging sums and counts across chunks and tiles. This yields 6,269,529 centroids.
3. **Transform heights and coordinates.** The study assumes EPSG:25832 and DHHN2016 heights. These assumptions do not certify absolute accuracy. Convert XY to geographic coordinates, apply the BKG GCG2016 geoid correction to obtain ellipsoidal height, then convert to ECEF using the inverse EPSG:4978 to 25832 transform. For row vectors use `(ecef - t) @ R` from the sample README's local-to-ECEF matrix. Save float32 XYZ as `AERIAL_LOCAL.ply`.
4. **Apply the historical vertical calibration once.** Add **+0.9491179759106423 m** to local aerial Z in float64 and store float32 in `ALIGNED_AERIAL/AERIAL_ALIGNED.ply`. Leave XY and mobile points unchanged. This empirical offset is the negative median vertical displacement at the ten training scanner origins, computed from historical scanner-1 GICP matrices. The demo uses the frozen scalar. Scan 04061 contributed to calibration, as did study site 02616. The [audit code](check_tum.py) can rederive the value from local records.
5. **Prepare a pair.** For each scanner retain finite points within 60 m of its own VIEWPOINT. Express both sets in scanner 1 axes and apply the fixed mounting rotation in [tum_pairs.py](tum_pairs.py). It levels the normalized componentwise median of the local up vectors from 20 earlier sites. The matched scans are concatenated once. Crop the map within 80 m horizontally of the prior. Subtract the origin defined by prior XY and median crop Z. Use 0.5 m voxel centroids and at most 20,000 points per cloud. Sampling uses sorted indices without replacement from NumPy SeedSequence with [20261101, numeric scan ID, stream], using streams 100 and 101 for source and target. Reject fewer than 200 centroids.
6. **Separate inputs and labels.** `inputs/primary/ID.npz` contains only source and target. `labels/primary/ID.json` holds origin, prior, hashes, georeference G and the complete local grid of initial poses. With scanner-1 pose (R,t), level matrix L and crop origin o, G has rotation `R @ L.T` and translation `t - o`. G maps levelled source into target coordinates.
7. **Displace the initial pose.** Let B be a translation to the scanner origin in target coordinates, and D the requested horizontal translation and yaw around +Z. For column vectors, `T_init = B @ D @ inv(B) @ G`. This rotates about the scanner. The input arrays and crop stay fixed. `view/poses.json` records the demo transform and its inverse displacement in ENU. Positive yaw turns east toward north. Defaults are +5 m east and +10°. When any custom offset is supplied, omitted components are zero. Use `--case t5_y10_d0` instead of manual offsets to display an actual grid case. The grid combines magnitudes 0, 2, 5, 10 and 20 in metres and degrees, three seeded directions and random yaw signs, seeded with 20261101 + numeric scan ID. Duplicate matrices are removed. The zero start is included.

## Replay the frozen study

Obtain the full MLS sequence from the provider and the frozen selection from an authorized study archive. Set `MLS` to the directory containing both scanner folders and `E` to the directory containing `sites.json`, `inputs`, `labels` and `local`. These paths are supplied locally. The public demo does not require them.

```bash
python study/map/tum_pairs.py "$D/data" "$D/frozen" --full-mls "$MLS" \
  --sites "$E/sites.json" --scan 02606 --case t5_y10_d0
python study/map/check_tum.py "$D/data" --pairs "$D/frozen" --archive "$E"
python study/map/compare_tum.py "$D/frozen" "$D/frozen-scenes"
```

The [historical selection](../final_evaluation/course_extension_20261125/select_sites.py) depends on the earlier survey, exposure inventory and trajectory. Replay uses its frozen IDs, verifies both raw file hashes per site, derives the mounting rotation again and checks the prior against the midpoint 50 rows earlier in the 8,878-ID sequence, rounded to 10 m. Each fourth site starting at rank 1 also uses three variants, with 1 m voxels, a 10,000-point cap or a seeded 10 m prior displacement respectively. Two alternate correspondence gates reuse primary inputs. The original [pair builder](../final_evaluation/course_extension_20261125/prepare.py) and [grid driver](../final_evaluation/course_extension_20261125/local_grid.py) document the research protocol. Timing and exposure metadata are outside this input replay.

For an independent check of the height constant, run `python study/map/check_tum.py "$D/data" --calibration-root "$ASSETS"`. The authorized root must contain `dsm_targets/calibrated_z_from_train10/calibration_manifest.json` and `gicp_diagnostics/fullroute20/laserscanner1_d3/results.json`. It checks the displacements at sensor origins and recalculates the median without fitting. The public files alone cannot reconstruct this training history.

### Verification record

On Linux with Python 3.12.3 and the [pinned environment](requirements-tum.txt), the 60 PCDs, 30 fused PLYs (5,869,656 points) and both aerial PLYs matched the historical bytes. The checker pins SHA-256 for each map and for each scanner and fused series concatenated in ascending ID order. The public run generated 30 pairs and 2,038 grid starts including zero. The separate archive comparison reproduced all 56 NPZ files byte for byte and checked 19,712 stored initial matrices across six settings and four methods, including repeated starts and zero poses. These counts describe preparation checks. They are not independent trials or success rates. Other numerical libraries can change rounding. The checker reports exact NPZ matches separately and tests arrays to absolute tolerance 1e-10 and poses to 1e-12.

The historical [three-second NDT preparation](../../NDT.md#three-second-public-route) uses a different 5 m submap centred on 04075. In the registration environment, use `python public_ndt.py --zip "$D/inputs/mls1tumcc3sec.zip" --aerial "$D/data/ALIGNED_AERIAL/AERIAL_ALIGNED.ply" --out "$D/submap" --prepare-only` for that input alone.

## Data access and credit

- [Fraunhofer IOSB, TUM-MLS-2016](https://www.iosb.fraunhofer.de/en/competences/image-exploitation/object-recognition/3d-data/datasets/tum-mls-2016.html), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Cite [Gehrung et al. (2017)](https://doi.org/10.5194/isprs-annals-IV-1-W1-107-2017) and [Zhu et al. (2020)](https://doi.org/10.3390/rs12111875).
- Bavarian State Mapping Agency, [four airborne tiles listed by TUM2TWIN](https://tum2t.win/datasets/pc-als). Follow the provider's current terms.
- BKG, [GCG2016 grid via PROJ](https://cdn.proj.org/de_bkg_gcg2016.tif), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as credited in the grid metadata.

Keep raw data, derived geometry, CloudCompare scenes, local manifests, archive files and logs outside Git. The scripts fetch public inputs directly from their providers.
