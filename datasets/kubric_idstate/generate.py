"""Step 2 driver: render every clip of a plan. Resumable; finished clips are skipped.

    python3 generate.py --root ROOT --cache CACHE [--shard 0/8] [--only videos|factorial]

Each clip runs in its own process because Blender keeps global state. Factorial groups replay their base
video, so render all videos before (or with) them.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import config as C
from layout import clip_dir, read_jsonl


def jobs(root: Path, only: str | None):
    if only != "factorial":
        for v in read_jsonl(root / "videos.jsonl"):
            yield clip_dir(root, v["id"]), ["--video", v["id"]], None
    if only != "videos":
        for g in read_jsonl(root / "groups.jsonl"):
            for h in g["sources"]:
                yield clip_dir(root, g["id"], h), ["--group", g["id"], "--source", h], clip_dir(root, g["base"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: render every n-th clip starting at i")
    ap.add_argument("--only", choices=["videos", "factorial"])
    ap.add_argument("--samples", type=int, default=C.SAMPLES_PER_PIXEL)
    args = ap.parse_args()
    i, n = map(int, args.shard.split("/"))
    failed = []
    for j, (out, job, needs) in enumerate(jobs(args.root, args.only)):
        if j % n != i or out.exists():
            continue
        if needs is not None and not needs.exists():
            print(f"[skip] {out}: base video not rendered yet", flush=True)
            failed.append(out)
            continue
        print(f"[render] {out}", flush=True)
        cmd = [sys.executable, str(Path(__file__).with_name("render.py")), "--root", str(args.root),
               "--cache", str(args.cache), "--samples", str(args.samples), *job]
        if subprocess.run(cmd).returncode or not out.exists():
            failed.append(out)
    if failed:
        raise SystemExit(f"{len(failed)} clips missing; rerun to retry. First: {failed[0]}")


if __name__ == "__main__":
    main()
