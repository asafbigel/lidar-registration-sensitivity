"""Small offline checks. Run with the map environment, without any dataset."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from build_tum import COLORS, aggregate, write_ply
from fetch_tum import SAMPLE, download
from portable_reconstruction.frames import apply
from portable_reconstruction.io import decode_ply, xyz
from tum_pairs import LEVEL, downsample, make_source, rigid_transform, starts


class PreparationTests(unittest.TestCase):
    def test_corrupt_cache_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / SAMPLE
            path.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                download(Path(d), SAMPLE)
            self.assertEqual(path.read_bytes(), b"broken")

    def test_fusion_order_and_fields(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "scan.ply"
            parts = [np.array([[1.0, 2.0, 3.0]]), np.array([[-4.0, 5.0, 6.0]])]
            write_ply(path, parts, COLORS, "12345")
            data, _ = decode_ply(path.read_bytes())
            np.testing.assert_array_equal(data["sensor_id"], [1, 2])
            np.testing.assert_array_equal(xyz(data), np.concatenate(parts))
            self.assertTrue(np.isnan(data["intensity"]).all())

    def test_voxel_across_chunks(self):
        key = np.array([[1, 2, 3], [1, 2, 3]])
        _, sums, counts = aggregate(key, np.array([[3, 6, 9], [5, 6, 7]]), np.array([3, 1]))
        np.testing.assert_array_equal(sums / counts[:, None], [[2, 3, 4]])

    def test_range_is_relative_to_each_sensor(self):
        first = rigid_transform([100, 0, 0])
        second = rigid_transform([101, 0, 0])
        points = np.array([[160.0, 0.0, 0.0], [161.0, 0.0, 0.0], [162.0, 0.0, 0.0]])
        result = make_source([(points, first), (points, second)])
        np.testing.assert_allclose(result @ LEVEL, [[60, 0, 0], [60, 0, 0], [61, 0, 0]], atol=1e-12)

    def test_pivot_and_translation(self):
        G = rigid_transform([1000, -456, 9], 23.0)
        poses = starts("04078", G)
        np.testing.assert_allclose(poses["t0_y0_d0"], G)
        for name, p in poses.items():
            distance = float(name.split("_")[0][1:])
            origin = apply(np.zeros((1, 3)), np.asarray(p))[0]
            self.assertAlmostEqual(np.linalg.norm(origin - G[:3, 3]), distance)
            self.assertEqual(origin[2], 9)

    def test_sampling_is_deterministic(self):
        points = np.arange(63000).reshape(-1, 3).astype(float)
        a = downsample(points, "04078", 101, "cap10k")
        b = downsample(points, "04078", 101, "cap10k")
        self.assertEqual(len(a), 10000)
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
