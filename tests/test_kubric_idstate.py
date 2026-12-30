"""Tests of the Kubric-IDState planner, geometry and protocol builder on synthetic states (no Kubric)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).parents[1] / "datasets" / "kubric_idstate"
sys.path.insert(0, str(CODE))
import config as C  # noqa: E402
from geometry import matrix_to_euler, quat_to_matrix, silhouette_area, state_vectors  # noqa: E402
from layout import clip_dir, read_jsonl  # noqa: E402
from plan import make_plan  # noqa: E402


@pytest.fixture(scope="module")
def plan():
    gso = {"assets": {f"{f}_{i}": {"metadata": {"category": f}}
                      for fams in C.FAMILIES.values() for f in fams for i in range(20)}}
    gso["assets"]["unknown"] = {"metadata": {"category": "None"}}
    return make_plan(gso, {"assets": {"sky": {}, "room": {}}}, seed=0, scale=0.02)


def test_plan(plan):
    handles, videos, groups = plan
    assert "unknown" not in {h for hs in handles.values() for h in hs}
    families = [set(hs.values()) for hs in handles.values()]
    assert not (families[0] & families[1] or families[0] & families[2] or families[1] & families[2])
    assert {s: sum(v["split"] == s for v in videos) for s in C.SPLIT_VIDEOS} == {"probe_train": 120, "val": 40, "test": 40}
    for v in videos:
        hs = [o["handle"] for o in v["objects"]]
        assert C.MIN_OBJECTS <= len(hs) <= C.MAX_OBJECTS and len(set(hs)) == len(hs)
        assert set(hs) <= set(handles[v["split"]])
    by_id = {v["id"]: v for v in videos}
    for g in groups:
        assert len(set(g["sources"])) == C.GALLERY_SIZE - 1
        assert not set(g["sources"]) & {o["handle"] for o in by_id[g["base"]]["objects"]}
    assert sum(C.SPLIT_VIDEOS.values()) == 10_000


def test_geometry():
    q = np.random.default_rng(0).normal(size=(50, 4))
    R = quat_to_matrix(q)
    assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3)) and np.allclose(np.linalg.det(R), 1)
    a, b, c = matrix_to_euler(R).T
    z, o = np.zeros(50), np.ones(50)
    Rx = np.stack([o, z, z, z, np.cos(a), -np.sin(a), z, np.sin(a), np.cos(a)], -1).reshape(-1, 3, 3)
    Ry = np.stack([np.cos(b), z, np.sin(b), z, o, z, -np.sin(b), z, np.cos(b)], -1).reshape(-1, 3, 3)
    Rz = np.stack([np.cos(c), -np.sin(c), z, np.sin(c), np.cos(c), z, z, z, o], -1).reshape(-1, 3, 3)
    assert np.allclose(Rz @ Ry @ Rx, R)
    # 1x1 square, 10 units in front of an unrotated camera: (focal / sensor * res / 10)^2 pixels
    pts = np.array([[-.5, -.5, -10], [.5, -.5, -10], [.5, .5, -10], [-.5, .5, -10]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    cam = ([0, 0, 0], [1, 0, 0, 0], 256, 35.0, 32.0)
    assert silhouette_area(pts, tris, *cam) == pytest.approx(28.0**2, rel=0.03)
    # partly outside the frame still counts in full
    assert silhouette_area(pts + [4.5, 0, 0], tris, *cam) == pytest.approx(28.0**2, rel=0.03)


def fake_state(video, rng, center=None, vis=None):
    K, T = len(video["objects"]), C.NUM_FRAMES
    quat = lambda *s: (lambda q: q / np.linalg.norm(q, axis=-1, keepdims=True))(rng.normal(size=(*s, 4)))  # noqa: E731
    vis = rng.uniform(0.0, 1.0, (K, T)) if vis is None else vis
    return dict(center=rng.normal(size=(K, T, 3)), quaternion=quat(K, T), size=np.array([o["size"] for o in video["objects"]]),
                visible_fraction=vis, visible_pixels=np.full((K, T), 500), amodal_pixels=np.full((K, T), 900.0),
                camera_position=rng.normal(size=(T, 3)), camera_quaternion=quat(T), sun_direction=np.tile([0, 0, 1.0], (T, 1)),
                sun_intensity=np.ones(T), ambient=np.ones(T))


def test_protocols(plan, tmp_path):
    handles, videos, groups = plan
    rng = np.random.default_rng(1)
    for name, rows in (("videos", videos), ("groups", groups)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    by_id = {v["id"]: v for v in videos}
    clips = [(clip_dir(tmp_path, v["id"]), v, None) for v in videos]
    for g in groups:
        b = by_id[g["base"]]
        clips += [(clip_dir(tmp_path, g["id"], h), b, np.ones((len(b["objects"]), C.NUM_FRAMES))) for h in g["sources"]]
    for path, v, vis in clips:
        path.mkdir(parents=True)
        np.savez(path / "state.npz", **fake_state(v, rng, vis=vis))
    subprocess.run([sys.executable, str(CODE / "build_protocols.py"), "--root", str(tmp_path)], check=True)
    P = tmp_path / "protocols"

    def handle_of(f):  # identity shown by a base-video fragment
        return by_id[Path(f["clip"]).name]["objects"][f["slot"]]["handle"]

    cross = read_jsonl(P / "cross_rendering.jsonl")
    assert cross
    for r in cross:
        shown = [handle_of(f) for f in r["gallery"]]
        assert len(set(shown)) == C.GALLERY_SIZE and shown.index(handle_of(r["query"])) == r["positive"]
        assert r["query"]["clip"] not in {f["clip"] for f in r["gallery"]}
    within = read_jsonl(P / "within_track.jsonl")
    assert within
    for r in within:
        frames = {tuple(f["frames"]) for f in r["gallery"]}
        assert len(r["gallery"]) == C.GALLERY_SIZE and len(frames) == 1
        assert len(r["query"]["frames"]) == C.FRAGMENT_LEN and not set(r["query"]["frames"]) & set(frames.pop())
        assert r["gallery"][r["positive"]]["clip"] == r["query"]["clip"]
    recomposition = read_jsonl(P / "recomposition.jsonl")
    assert recomposition
    for r in recomposition:
        assert r["target"] != 0 and Path(r["candidates"][r["target"]]).name == r["source_handle"] == handle_of(r["source"])
        assert r["source"]["clip"] != r["state"]["clip"]

    norm = json.loads((P / "normalization.json").read_text())
    qs = []
    for v in videos:
        if v["split"] == "probe_train":
            s = dict(np.load(clip_dir(tmp_path, v["id"]) / "state.npz"))
            qs.append(state_vectors(s)[s["visible_fraction"] >= C.MIN_VISIBLE_FRACTION])
    assert np.allclose(np.concatenate(qs).mean(0), norm["mean"])
