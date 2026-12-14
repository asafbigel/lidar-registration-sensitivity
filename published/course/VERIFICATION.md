# Munich results report verification

## GitHub edition · 14 December 2026

The [public PDF](../report.pdf) and [offline HTML](../munich.html) were built from a clean export of the staged code and bundled tables. All 48 input CSVs and both supporting JSON files matched the previously published December 9 dataset byte for byte. The dataset description was copyedited. The build used no estimators or inference.

- The 90 downloadable tables and 161 entries in the [asset archive](report_assets.zip) matched the corresponding local files byte for byte. The manifest lists SHA-256 hashes. The archive includes 25 figures and 12 table datasets.
- All 74 historical comparisons and two focused archive tests passed. Browser checks passed on desktop, mobile, tablet and reduced-motion layouts. All 22 PDF pages were rendered and reviewed.
- The public build excludes three restricted point-cloud illustrations, their projected samples and the associated example table. The section below records the full authorized build.

## Full local edition

13 December 2026. The local report was built with the revised reporting source in the working tree based on commit `c90950f9017a37619621cdea324723f987e1f784`. Both editions use the original four local methods. NDT requires an explicit flag and separate data.

| Check | Evidence |
|---|---|
| Historical results | 48 frozen input CSVs were byte-identical to the build copies. All 74 historical numerical CSV comparisons passed, including the stopping-state and parameter-label conversions. Verified 539 archive SHA-256 entries covering stored local results, inputs, labels, global decisions and original tables. |
| Cohorts | 19,424 local records, 8,624 primary records across 32 sites. The matched comparison has 20 sites and 1,344 starts per method. The primary coarse table has 30 eligible pairs per arm. |
| Saved geometry | Three examples, fixed views and a shared metric scale across stages. Checked 216,000 projected point instances against the prepared NPZs and saved poses, including the input, local-result and selected global-decision hashes. Each example has its selection rule, initial and final pose errors and strict outcome. |
| Numerical analysis | Recomputed all rescue counts, including displacement strata, from site-level misses and the original coarse decisions. Checked local medians and 90th percentile times, both empirical error curves and common-reference strict totals. |
| Report replay | The frozen table ZIP with the private display cache and the extracted table directory with original poses produced byte-identical HTML and asset manifests. |
| Browser and PDF | Desktop, mobile, tablet and reduced-motion Chromium checks passed offline, including image decoding, downloads, charts, section links and disclosures. The final HTML is byte-identical to the browser-tested build. All 23 PDF pages were visually reviewed. Final rendered pages matched the inspected PNGs pixel for pixel. Verified 23 page numbers, 28 figure numbers and 16 table numbers. |
| Reusable exports | 28 figures with plotting CSV, vector PDF, SVG, 300 dpi PNG and caption. 13 table datasets in CSV, Markdown and LaTeX. All 180 asset entries passed their integrity and format checks. The asset ZIP has 181 files including its manifest. All 13 LaTeX tables compiled together with Tectonic. The offline HTML ZIP contains 94 CSVs. |
| Software checks | The existing synthetic adapter smoke test passed on one temporary generated pair. Two tests initially skipped for lack of a dataset at the default path. Both passed when supplied the archived Munich dataset. No Munich estimator or model training ran. |

## English copyedit · 14 December 2026

The published HTML and PDF use consistent US English across the narrative, captions and table labels. All numeric fields and row counts in the 94 CSV tables matched the previous edition, and all 48 source CSV files matched byte for byte. All 28 chart downloads, four browser views, 23 rendered pages and 180 asset checksums were checked. The original study inputs were used to render these outputs.

## Reproduction

From the repository root with the reporting dependencies installed, choose a fresh output directory. The first command reproduces the public edition in a fresh checkout. The archive build and geometry validation require authorized inputs.

```sh
python reporting/build.py --out ../munich-results
python reporting/build.py /path/to/munich-tables --geometry-root /path/to/course_extension_20261125 --out ../archive-results
python reporting/tests/check_course.py /path/to/historical-report ../munich-results
python reporting/tests/check_assets.py ../archive-results /path/to/munich-tables /path/to/course_extension_20261125
python reporting/tests/check_pdf.py ../munich-results
node reporting/tests/course_browser.cjs ../munich-results
```

See the [generator documentation](../../reporting/README.md) for the local display cache, dependencies and Overleaf usage. The generator writes SHA256SUMS and report_assets/manifest.json. Public redistribution rights for the underlying geometry or its projected coordinates have not been established.

## Interpretation

At all 20 shared sites each local method missed at least one start, explaining the identical rows in the original site-level rescue chart. The failed-start analysis distinguishes methods. For point-to-plane ICP, FPFH Plus recovered the fixed pair at sites accounting for 211 of 644 misses. Perfect failure detection would yield 911 of 1,344 starts in total. This upper bound reuses one stored decision per pair. End-to-end rescue was never measured.

The examples illustrate observed outcomes. Scan 04164 shows a 20 m and 20° injection, a point ICP miss, a GICP recovery and contrasting saved coarse outcomes. Scan 01424 records an ICP stopping flag despite a 9.34 m and 10.46° final error against the plane reference. Scan 05038 illustrates the five stages near the median initial overlap. An independent survey pose, unobserved conditional pipeline decisions and estimates of event frequency from the selected examples cannot be derived. The site screening and previous scanner-1 scoring limit interpretation across new routes.
