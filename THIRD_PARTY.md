# Attribution and access

The study integrates data preparation, controlled perturbations, experiment orchestration, analysis, visualization and registration adapters. AI assistance was used in development and packaging. The map reconstruction utilities adapt earlier local benchmark code. The release replaces workstation-specific paths and adds separate archive replay and baseline entry points.

- [small_gicp](https://github.com/koide3/small_gicp), Kenji Koide, MIT, supplies the local estimators.
- [Open3D](https://github.com/isl-org/Open3D), MIT, supplies normals, FPFH and RANSAC.
- [GeoTransformer](https://github.com/qinzheng93/GeoTransformer), Qin et al., CVPR 2022, MIT repository, supplies the network, matching and local-to-global estimator. The study uses KITTI weights without retraining. See setup_learned.sh for the pinned revision, download and SHA-256. The local patch adjusts a build include. The worker suppresses unused reference diagnostics and chunks attention for memory. The custom solver is a separate experiment.
- The TUM-MLS-2016 sequence requires authorized access through the provider. A public sample cannot reproduce the complete cohort. Obtain the Bavarian ALS tiles through TUM2TWIN or the responsible mapping authority. Verify acquisition, geoid and redistribution terms before sharing data or weights.

The target uses four tiles (690/691 by 5335/5336), conversion into the local MLS frame and an empirical vertical offset of +0.94911798 m already applied to the aligned mosaic. Do not apply it twice. The calibration set and evaluation set share scan 02616. Report a sensitivity check excluding this scan.

Retain upstream notices and cite the corresponding papers and data providers. No blanket redistribution license is assigned by this repository.

### Optional NDT backend

The source bridge calls [PCL 1.14](https://github.com/PointCloudLibrary/pcl/tree/pcl-1.14.0) NormalDistributionsTransform. PCL uses the BSD license with component-specific notices. Install PCL, Eigen, Boost and FLANN separately under their respective terms. No precompiled bridge, workstation wrapper or vendor source is bundled. The synthetic regression fixture contains numerical outputs. The public MLS sample has Fraunhofer IOSB CC BY-NC-SA 4.0 terms. The aligned airborne map requires separate access and attribution. See NDT.md.
