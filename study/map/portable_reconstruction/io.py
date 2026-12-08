import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("LIDAR_DATA", "datasets/TUM_ALIGNED_DATASET_PER_SCAN"))
READS = {}


def snapshot(path):
    s = Path(path).stat()
    return (s.st_size, s.st_atime_ns, s.st_mtime_ns, s.st_ctime_ns, s.st_ino)


@contextlib.contextmanager
def source_file(path):
    path = Path(path)
    before = snapshot(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOATIME)
    try:
        with os.fdopen(fd, "rb") as stream:
            yield stream
    finally:
        if snapshot(path) != before:
            raise RuntimeError(f"Source changed while reading: {path}")


def read_bytes(path):
    with source_file(path) as stream:
        data = stream.read()
    READS[str(path)] = {
        "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "scope": "whole file", "metadata_unchanged": True,
    }
    return data


def read_json(path):
    return json.loads(read_bytes(path))


def output_path(path):
    path = Path(path).resolve()
    if ROOT not in path.parents:
        raise ValueError(f"Output must be below {ROOT}: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, data):
    path = output_path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an unexplained empty result table")
    path = output_path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def pcd_header(stream):
    header = {}
    raw = bytearray()
    for _ in range(80):
        line = stream.readline(4096)
        if not line or not line.endswith(b"\n"):
            raise ValueError("Truncated or oversized PCD header")
        raw.extend(line)
        fields = line.decode("ascii").split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0] in header:
            raise ValueError(f"Repeated PCD field: {fields[0]}")
        header[fields[0]] = fields[1:]
        if fields[0] == "DATA":
            return header, bytes(raw)
    raise ValueError("Missing PCD DATA declaration")


def read_header(path):
    with source_file(path) as stream:
        header, raw = pcd_header(stream)
    READS.setdefault(str(path), {
        "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
        "scope": "header only", "metadata_unchanged": True,
    })
    return header


def decode_pcd(raw):
    import io

    stream = io.BytesIO(raw)
    header, prefix = pcd_header(stream)
    required = ("FIELDS", "SIZE", "TYPE", "COUNT", "POINTS", "WIDTH", "HEIGHT", "DATA")
    if any(key not in header for key in required):
        raise ValueError("Incomplete PCD schema")
    if header["DATA"] != ["binary"]:
        raise ValueError("Only audited binary PCD is supported")
    lengths = [len(header[key]) for key in ("FIELDS", "SIZE", "TYPE", "COUNT")]
    if len(set(lengths)) != 1 or len(set(header["FIELDS"])) != lengths[0]:
        raise ValueError("Mismatched or duplicate PCD field declarations")
    kinds = {"F": "f", "I": "i", "U": "u"}
    dtype = []
    for name, size, kind, count in zip(
        header["FIELDS"], header["SIZE"], header["TYPE"], header["COUNT"], strict=True
    ):
        size, count = int(size), int(count)
        if kind not in kinds or size not in (1, 2, 4, 8) or count < 1:
            raise ValueError("Unsupported PCD type")
        if kind == "F" and size not in (4, 8):
            raise ValueError("Unsupported floating PCD type")
        field = "<" + kinds[kind] + str(size)
        dtype.append((name, field) if count == 1 else (name, field, (count,)))
    dtype = np.dtype(dtype)
    n = int(header["POINTS"][0])
    if n < 0 or n != int(header["WIDTH"][0]) * int(header["HEIGHT"][0]):
        raise ValueError("Inconsistent organized PCD dimensions")
    if len(raw) != len(prefix) + n * dtype.itemsize:
        raise ValueError("PCD payload length mismatch")
    return np.frombuffer(raw, dtype=dtype, count=n, offset=len(prefix)), header


def decode_ply(raw):
    end = raw.find(b"end_header\n")
    if end < 0 or end > 32768:
        raise ValueError("Missing or oversized PLY header")
    offset = end + len(b"end_header\n")
    lines = raw[:offset].decode("ascii").splitlines()
    if lines[:2] != ["ply", "format binary_little_endian 1.0"]:
        raise ValueError("Only binary little-endian PLY is supported")
    kinds = {"float": "<f4", "double": "<f8", "uchar": "u1", "uint": "<u4",
             "int": "<i4", "ushort": "<u2", "short": "<i2", "char": "i1"}
    count = None
    fields = []
    for line in lines[2:]:
        words = line.split()
        if not words or words[0] in ("comment", "end_header"):
            continue
        if words[0] == "element":
            if count is not None or words[1] != "vertex":
                raise ValueError("Only one vertex element is supported")
            count = int(words[2])
        elif words[0] == "property":
            if count is None or len(words) != 3 or words[1] not in kinds:
                raise ValueError("Unsupported PLY property")
            fields.append((words[2], kinds[words[1]]))
        else:
            raise ValueError(f"Unsupported PLY declaration: {line}")
    dtype = np.dtype(fields)
    if count is None or count < 0 or len(raw) != offset + count * dtype.itemsize:
        raise ValueError("PLY payload length mismatch")
    return np.frombuffer(raw, dtype=dtype, count=count, offset=offset), lines


def read_cloud(path):
    path = Path(path)
    raw = read_bytes(path)
    if path.suffix == ".pcd":
        return decode_pcd(raw)
    if path.suffix == ".ply":
        return decode_ply(raw)
    raise ValueError(f"Unsupported cloud suffix: {path}")


def xyz(records, finite_only=False):
    if any(name not in records.dtype.names for name in ("x", "y", "z")):
        raise ValueError("Cloud has no XYZ fields")
    result = np.column_stack([records[key] for key in ("x", "y", "z")]).astype(np.float64)
    mask = np.isfinite(result).all(axis=1)
    if not finite_only and not mask.all():
        raise ValueError("Nonfinite XYZ requires an explicit filtering policy")
    return result[mask] if finite_only else result
