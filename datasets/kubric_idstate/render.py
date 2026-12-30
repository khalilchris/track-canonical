"""Step 2 worker: simulate and render ONE clip. Runs inside the Kubric container (see generate.py).

    python3 render.py --root ROOT --cache CACHE --video test_00012
    python3 render.py --root ROOT --cache CACHE --group group_test_00012 --source <handle>

With --group, the base video's recorded trajectories, camera, light and background are replayed and only
the identity in the target slot changes, which gives the exact counterfactual image.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import bpy
import kubric as kb
import numpy as np
from kubric.renderer import Blender
from kubric.simulator import PyBullet
from PIL import Image

import assets
import config as C
from geometry import load_obj_mesh, quat_to_matrix, silhouette_area
from layout import clip_dir, read_jsonl, target_slot


class Source:
    """Kubric AssetSource reading from the local download cache."""

    def __init__(self, name, cache, scratch):
        self.name, self.cache = name, cache
        self.src = kb.AssetSource(name=name, data_dir=str(Path(cache) / name),
                                  assets=assets.manifest(name, cache)["assets"], scratch_dir=scratch)

    def create(self, asset_id, **kw):
        assets.fetch(self.name, asset_id, self.cache)
        return self.src.create(asset_id=asset_id, **kw)


def lerp(a, b, frame):
    w = frame / (C.NUM_FRAMES - 1)
    return (1 - w) * np.asarray(a, float) + w * np.asarray(b, float)


def sun_at(light, frame):
    az, el = np.radians(lerp(*light["azimuth"], frame)), np.radians(lerp(*light["elevation"], frame))
    direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])  # towards the sun
    return direction, float(np.exp(lerp(*np.log(light["intensity"]), frame)))


def add_object(scene, gso, slot, handle, size):
    # Not named after the handle: Blender truncates names to 63 characters, and Kubric finds an object's
    # mask by hashing its name, so objects with long handles would silently vanish from the segmentation.
    obj = gso.create(handle, name=f"slot{slot}")
    extent = np.asarray(obj.bounds[1]) - np.asarray(obj.bounds[0])
    obj.scale = size / extent.max()
    scene += obj
    return obj


def center_offset(obj):
    """Scaled bounding-box center in the object frame."""
    return np.asarray(obj.scale) * (np.asarray(obj.bounds[0]) + np.asarray(obj.bounds[1])) / 2


def simulate(scene, simulator, objs, rng):
    """Drop and toss the objects. Returns centers [K, T, 3] and quaternions [K, T, 4]."""
    for obj in objs:
        obj.position = (0, 0, 1000 + 10 * objs.index(obj))  # parked until placed
    for obj in objs:
        region = np.array(C.SPAWN_REGION, float)
        for _ in range(5):
            try:
                kb.move_until_no_overlap(obj, simulator, spawn_region=region, rng=rng)
                break
            except RuntimeError:
                region[1, 2] += 2.0  # crowded: allow a higher drop
        else:
            raise RuntimeError(f"could not place {obj.asset_id}")
        obj.velocity = rng.uniform(-C.MAX_SPEED, C.MAX_SPEED, 3) * [1, 1, 0] - [obj.position[0], obj.position[1], 0]
    anim, _ = simulator.run(frame_start=0, frame_end=C.NUM_FRAMES - 1)
    quat = np.array([anim[o]["quaternion"] for o in objs])
    pos = np.array([anim[o]["position"] for o in objs])
    off = np.array([center_offset(o) for o in objs])
    return pos + np.einsum("ktij,kj->kti", quat_to_matrix(quat), off), quat


def render_clip(spec, out: Path, cache: Path, base_state=None, spp=C.SAMPLES_PER_PIXEL):
    scratch = tempfile.mkdtemp(prefix="idstate_")
    T, K = C.NUM_FRAMES, len(spec["objects"])
    scene = kb.Scene(resolution=(C.RESOLUTION, C.RESOLUTION), frame_start=0, frame_end=T - 1,
                     frame_rate=C.FRAME_RATE, step_rate=C.STEP_RATE)
    simulator = PyBullet(scene, scratch)
    renderer = Blender(scene, scratch, use_denoising=True, samples_per_pixel=spp)
    kubasic, gso, hdri = (Source(n, cache, scratch) for n in ("KuBasic", "GSO", "HDRI_haven"))

    dome = kubasic.create("dome", name="dome", friction=0.3, restitution=0.5, static=True, background=True)
    scene += dome
    nodes = dome.linked_objects[renderer].data.materials[0].node_tree.nodes
    nodes["Image Texture"].image = bpy.data.images.load(hdri.create(spec["background"]).filename)

    objs = [add_object(scene, gso, k, o["handle"], o["size"]) for k, o in enumerate(spec["objects"])]
    if base_state is None:
        center, quat = simulate(scene, simulator, objs, np.random.RandomState(spec["seed"]))
    else:
        center, quat = base_state["center"], base_state["quaternion"]

    # Camera, light and object keyframes. Objects are (re)written from the bounding-box centers so that base
    # and counterfactual clips go through the same code path.
    light = spec["light"]
    scene.ambient_illumination = kb.Color(*[light["ambient"]] * 3)
    sun = kb.DirectionalLight(name="sun", intensity=1.0)
    scene += sun
    scene.camera = kb.PerspectiveCamera(focal_length=C.FOCAL_LENGTH, sensor_width=C.SENSOR_WIDTH)
    cam_pos, cam_quat, sun_dir, sun_int = [], [], [], []
    for t in range(T):
        scene.camera.position = lerp(spec["camera"]["start"], spec["camera"]["end"], t)
        scene.camera.look_at((0, 0, 0))
        d, sun.intensity = sun_at(light, t)
        sun.position = 30 * d
        sun.look_at((0, 0, 0))
        for item, keys in ((scene.camera, ("position", "quaternion")), (sun, ("position", "quaternion", "intensity"))):
            for key in keys:
                item.keyframe_insert(key, t)
        for k, obj in enumerate(objs):
            obj.quaternion = quat[k, t]
            obj.position = center[k, t] - quat_to_matrix(quat[k, t]) @ center_offset(obj)
            obj.keyframe_insert("position", t)
            obj.keyframe_insert("quaternion", t)
        cam_pos.append(np.array(scene.camera.position)), cam_quat.append(np.array(scene.camera.quaternion))
        sun_dir.append(d), sun_int.append(sun.intensity)

    stack = renderer.render(return_layers=("rgba", "segmentation"))
    raw = stack["segmentation"][..., 0]
    order = list(scene.assets)
    seg = np.zeros(raw.shape, np.uint8)  # 0 = background, k + 1 = slot k
    for k, obj in enumerate(objs):
        seg[raw == order.index(obj) + 1] = k + 1

    visible = np.stack([(seg == k + 1).sum((1, 2)) for k in range(K)])
    amodal = np.zeros(visible.shape)
    for k, obj in enumerate(objs):
        verts, tris = load_obj_mesh(obj.render_filename)
        off, scale = center_offset(obj), float(np.asarray(obj.scale).flat[0])
        for t in range(T):
            pts = (verts * scale - off) @ quat_to_matrix(quat[k, t]).T + center[k, t]
            amodal[k, t] = silhouette_area(pts, tris, cam_pos[t], cam_quat[t], C.RESOLUTION, C.FOCAL_LENGTH, C.SENSOR_WIDTH)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}_", dir=out.parent))
    for t in range(T):
        Image.fromarray(stack["rgba"][t][..., :3]).save(tmp / f"rgb_{t:02d}.png")
        Image.fromarray(seg[t]).save(tmp / f"seg_{t:02d}.png")
    np.savez_compressed(
        tmp / "state.npz", center=center, quaternion=quat, size=np.array([o["size"] for o in spec["objects"]]),
        visible_pixels=visible, amodal_pixels=amodal,
        visible_fraction=np.clip(visible / np.maximum(amodal, 1), 0, 1),
        camera_position=np.array(cam_pos), camera_quaternion=np.array(cam_quat),
        sun_direction=np.array(sun_dir), sun_intensity=np.array(sun_int), ambient=np.full(T, light["ambient"]))
    (tmp / "meta.json").write_text(json.dumps(spec, indent=1))
    tmp.chmod(0o755)
    os.rename(tmp, out)  # a clip directory exists only when complete
    shutil.rmtree(scratch, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--video")
    ap.add_argument("--group")
    ap.add_argument("--source")
    ap.add_argument("--samples", type=int, default=C.SAMPLES_PER_PIXEL)
    args = ap.parse_args()
    videos = {v["id"]: v for v in read_jsonl(args.root / "videos.jsonl")}
    if args.video:
        render_clip(videos[args.video], clip_dir(args.root, args.video), args.cache, spp=args.samples)
        return
    base = {g["id"]: g for g in read_jsonl(args.root / "groups.jsonl")}[args.group]["base"]
    state = dict(np.load(clip_dir(args.root, base) / "state.npz"))
    spec = json.loads(json.dumps(videos[base]))
    slot = target_slot(state)
    families = {h: f for hs in json.loads((args.root / "splits.json").read_text())["handles"].values() for h, f in hs.items()}
    spec["objects"][slot].update(handle=args.source, family=families[args.source])
    spec.update(group=args.group, base=base, target_slot=slot)
    render_clip(spec, clip_dir(args.root, args.group, args.source), args.cache, state, args.samples)


if __name__ == "__main__":
    main()
