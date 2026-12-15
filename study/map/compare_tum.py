"""Package local CloudCompare scenes and verify that every scene reopens."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from build_tum import COLORS, SCANS, write_ply
from portable_reconstruction.io import decode_ply, xyz


def pack(path, files):
    command = ["CloudCompare", "-SILENT", "-AUTO_SAVE", "OFF"]
    for file in files:
        command.extend(["-O", str(file.resolve(strict=True))])
    command.extend(["-C_EXPORT_FMT", "BIN", "-SAVE_CLOUDS", "ALL_AT_ONCE", "FILE", path.name])
    with path.with_suffix(".log").open("x") as log:
        subprocess.run(command, cwd=path.parent, check=True, stdout=log, stderr=subprocess.STDOUT)
    if not path.stat().st_size:
        raise ValueError("Empty CloudCompare file")
    result = subprocess.run(
        ["CloudCompare", "-SILENT", "-AUTO_SAVE", "OFF", "-O", path.name],
        cwd=path.parent,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    path.with_suffix(".reload.log").write_text(result.stdout)
    counts = [int(v) for v in re.findall(r"Found one cloud with (\d+) points", result.stdout)]
    expected = [len(decode_ply(file.read_bytes())[0]) for file in files]
    if sorted(counts) != sorted(expected):
        raise ValueError(f"Check {path.name} reload log for cloud counts or CLI format changes")
    print(path.name, expected, flush=True)


def package(run, out, data, original):
    scan = json.loads((run / "run.json").read_text())["scan"]
    view = run / "view"
    out.mkdir(parents=True, exist_ok=False)
    for name, layers in [
        ("shift", ["map", "nominal", "shifted"]),
        ("sensors", ["sensor_1", "sensor_2", "als_aligned"]),
        ("height", ["als_before", "als_aligned"]),
    ]:
        pack(out / f"{scan}_{name}.bin", [view / f"{s}.ply" for s in layers])
    if data:
        if scan not in SCANS:
            raise ValueError("Use --data only with a public scan")
        fused = data / "LIDAR_SCANS/fused_scans"
        files = []
        for sensor in (1, 2):
            parts = []
            for s in SCANS:
                records = decode_ply((fused / f"{s}.ply").read_bytes())[0]
                parts.append(xyz(records[records["sensor_id"] == sensor]))
            path = out / f"all_3s_sensor_{sensor}.ply"
            write_ply(path, [np.concatenate(parts)], [COLORS[sensor - 1]])
            files.append(path)
        pack(out / "three_seconds.bin", files)
        if original:
            paths = []
            for folder, name, color in [
                (original / "LIDAR_SCANS/fused_scans", "original", (255, 128, 36)),
                (fused, "rebuilt", (25, 225, 192)),
            ]:
                path = out / f"{name}_{scan}.ply"
                points = xyz(decode_ply((folder / f"{scan}.ply").read_bytes())[0])
                write_ply(path, [points], [color])
                paths.append(path)
            pack(out / f"{scan}_original_vs_rebuilt.bin", paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, help="Build the extra three-second scene")
    parser.add_argument("--original", type=Path, help="Local historical per-scan dataset")
    args = parser.parse_args()
    if args.original and not args.data:
        parser.error("--original requires --data")
    package(args.run, args.out, args.data, args.original)
