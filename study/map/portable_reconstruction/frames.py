import re

import numpy as np
from scipy.spatial.transform import Rotation

from .io import read_bytes


def validate_transform(transform, tolerance=1e-5):
    transform = np.asarray(transform, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Transform must be finite 4x4")
    rotation = transform[:3, :3]
    error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
    determinant = float(np.linalg.det(rotation))
    if (not np.allclose(transform[3], [0, 0, 0, 1], atol=tolerance, rtol=0)
            or error > tolerance or abs(determinant - 1) > tolerance):
        raise ValueError("Not a proper rigid transform")
    return {"orthogonality_max": error, "determinant": determinant}


def apply(points, transform):
    validate_transform(transform)
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


def viewpoint(header):
    values = np.asarray(header["VIEWPOINT"], dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("VIEWPOINT requires translation and wxyz quaternion")
    norm = np.linalg.norm(values[3:])
    if abs(norm - 1) > 1e-4:
        raise ValueError("Non-unit VIEWPOINT quaternion")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(values[[4, 5, 6, 3]]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def read_enu_to_ecef(path):
    text = read_bytes(path).decode("utf-8-sig")
    section = re.split(r"\(as rows of a 4x4\s+matrix\):", text, maxsplit=1)
    if len(section) != 2:
        raise ValueError("Original README matrix declaration not found")
    tokens = re.findall(r"^[-+]?\d+\.\d+\s*$", section[1], re.MULTILINE)[:16]
    if len(tokens) != 16:
        raise ValueError("Original README does not define 16 matrix entries")
    matrix = np.array([float(x) for x in tokens]).reshape(4, 4)
    validate_transform(matrix)
    return matrix


def rotation_error_deg(estimated, reference):
    validate_transform(estimated)
    validate_transform(reference)
    value = (np.trace(estimated[:3, :3] @ reference[:3, :3].T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(value, -1, 1))))


def displacement_at(transform, point):
    return apply(np.asarray(point).reshape(1, 3), transform)[0] - point
