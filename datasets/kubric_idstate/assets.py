"""Download-and-cache access to the public Kubric assets (standard library only)."""

from __future__ import annotations

import json
import os
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

import config as C


def _download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, path)
    return path


def manifest(source: str, cache: Path) -> dict:
    """source is 'GSO', 'HDRI_haven' or 'KuBasic'."""
    return json.loads(_download(f"{C.ASSET_URL}/{source}/{source}.json", Path(cache) / source / "manifest.json").read_text())


def fetch(source: str, asset_id: str, cache: Path) -> Path:
    name = f"{asset_id}.tar.gz"
    return _download(f"{C.ASSET_URL}/{source}/{urllib.parse.quote(name)}", Path(cache) / source / name)
