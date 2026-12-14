import json, os, sys, subprocess, tempfile, unittest
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
dataset = Path(os.environ.get("MUNICH_TEST_DATASET", root / "datasets/munich"))
sys.path.insert(0, str(root))
from story import load


class Checks(unittest.TestCase):
    @unittest.skipUnless(
        dataset.exists(), "Private Munich tables absent"
    )
    def test_archived(self):
        z, p, b, _ = load(dataset / "tables")
        self.assertEqual((len(z), len(p), len(b)), (19424, 8624, 360))
        self.assertEqual(
            p[p.common].groupby("method").plane.sum().to_dict(),
            dict(icp=523, plane_icp=700, gicp=692, vgicp=247),
        )
        q = b[(b.stage == "primary") & b.valid & (b.scan != "02616")]
        self.assertEqual(q.scan.nunique(), 29)
        self.assertEqual(
            q.groupby("method").plane.sum().to_dict(),
            dict(fpfh=0, geo=0, normalized_native=3, geo_plus=7, fpfh_plus=7),
        )

    @unittest.skipUnless(
        dataset.exists(), "Private Munich tables absent"
    )
    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            for k in ["local_trials", "local_checks"]:
                f = k + ".csv"
                v = pd.read_csv(dataset / "tables" / f, nrows=1)
                pd.concat([v, v]).to_csv(Path(d) / f, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load(Path(d))

    def test_new_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "another input"
            out = d / "another output"
            subprocess.run(
                [sys.executable, str(root / "tests/fixture.py"), str(data)], check=True
            )
            cmd = [
                sys.executable,
                str(root / "build.py"),
                str(data),
                "--html-only",
                "--out",
                str(out),
            ]
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            subprocess.run(cmd + ["--run-pairs"], check=True)
            self.assertEqual(json.loads((out / "summary.json").read_text())["sites"], 1)
            self.assertNotIn("Munich", (out / "index.html").read_text())
            self.assertNotIn(
                "shuffle", json.loads((out / "summary.json").read_text())["chapters"]
            )
            self.assertNotEqual(
                subprocess.run(cmd + ["--run-pairs"], capture_output=True).returncode, 0
            )


if __name__ == "__main__":
    unittest.main()
