"""Camera geometry, amodal silhouettes and the simulator state vector (numpy + Pillow only).

Quaternions are (w, x, y, z). Cameras follow Blender: +x right, +y up, looking along -z.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def quat_to_matrix(q) -> np.ndarray:
    q = np.asarray(q, np.float64)
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def matrix_to_euler(R: np.ndarray) -> np.ndarray:
    """XYZ Euler angles with R = Rz(c) Ry(b) Rx(a)."""
    b = np.arcsin(np.clip(-R[..., 2, 0], -1, 1))
    return np.stack([np.arctan2(R[..., 2, 1], R[..., 2, 2]), b, np.arctan2(R[..., 1, 0], R[..., 0, 0])], -1)


def load_obj_mesh(path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices [N, 3] and triangles [M, 3] of a Wavefront OBJ file."""
    verts, tris = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(p.split("/")[0]) for p in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                tris += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return np.array(verts), np.array(tris)


def silhouette_area(points_world, tris, cam_pos, cam_quat, res: int, focal: float, sensor: float,
                    pad: int = 1, supersample: int = 4) -> float:
    """Unoccluded area of a mesh in image pixels, including parts up to `pad` image widths outside the frame.

    Pillow paints every pixel a polygon touches, which inflates small objects; supersampling removes most
    of that bias.
    """
    pc = (points_world - np.asarray(cam_pos)) @ quat_to_matrix(cam_quat)  # row vectors: R^T (p - c)
    depth = -pc[:, 2]
    tris = tris[(depth[tris] > 1e-3).all(1)]
    d = np.maximum(depth, 1e-3)
    res *= supersample
    u = (0.5 + pad + focal / sensor * pc[:, 0] / d) * res - 0.5
    v = (0.5 + pad - focal / sensor * pc[:, 1] / d) * res - 0.5
    size = res * (1 + 2 * pad)
    img = Image.new("L", (size, size))
    draw = ImageDraw.Draw(img)
    for t in np.stack([u, v], -1)[tris].reshape(-1, 6).tolist():
        draw.polygon(t, fill=1)
    return np.count_nonzero(np.asarray(img)) / supersample**2


ATTRIBUTES = {  # columns of the state vector
    "position": slice(0, 3), "pose": slice(3, 9), "scale": slice(9, 10),
    "visibility": slice(10, 11), "illumination": slice(11, 17),
}


def state_vectors(s: dict) -> np.ndarray:
    """Unstandardized targets q_{t,i}: [K objects, T frames, 17].

    `s` holds the arrays of a video's state.npz. Position, pose and light direction are expressed in
    the camera frame; angles enter as (sin, cos).
    """
    Rc = quat_to_matrix(s["camera_quaternion"])  # [T, 3, 3]
    K, T = s["center"].shape[:2]
    pos = np.einsum("tji,ktj->kti", Rc, s["center"] - s["camera_position"][None])
    euler = matrix_to_euler(np.einsum("tji,ktjl->ktil", Rc, quat_to_matrix(s["quaternion"])))
    to_sun = np.einsum("tji,tj->ti", Rc, s["sun_direction"])
    az, el = np.arctan2(to_sun[:, 1], to_sun[:, 0]), np.arcsin(np.clip(to_sun[:, 2], -1, 1))
    light = np.stack([np.sin(az), np.cos(az), np.sin(el), np.cos(el), np.log(s["sun_intensity"]),
                      np.log(s["ambient"])], -1)
    return np.concatenate([
        pos, np.sin(euler), np.cos(euler),
        np.broadcast_to(np.log(s["size"])[:, None, None], (K, T, 1)),
        s["visible_fraction"][..., None],
        np.broadcast_to(light, (K, T, 6)),
    ], -1)
