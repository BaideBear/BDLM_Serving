"""Pinned upstream bytes. Downloads are explicit; imports are offline."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen


LOCK_PATH = Path(__file__).with_name("sources.lock.json")
LOCK_SHA256 = "b07b960abf2920c2938fcbf83823ce6de119c814d4a90d0e095fab1f8470a5f3"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def parse_json(raw):
    def invalid(value):
        raise ValueError(f"non-finite JSON value: {value}")
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=invalid)


def jsonl(raw: bytes) -> list:
    # Blank records are rejected; don't silently shrink an evaluation set.
    return [parse_json(line) for line in raw.splitlines()]


def relative_path(name: str) -> Path:
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or "\\" in name
            or any(part in (".", "..", "") for part in name.split("/"))):
        raise ValueError(f"invalid relative asset path: {name!r}")
    return Path(*path.parts)


def load_lock() -> dict:
    raw = LOCK_PATH.read_bytes()
    if sha256(raw) != LOCK_SHA256:
        raise ValueError("sources.lock.json SHA-256 mismatch")
    lock = parse_json(raw)
    if lock["schema"] != "other-scoring-sources/v1":
        raise ValueError("unknown source-lock schema")
    for name in lock["assets"]:
        relative_path(name)
    return lock


class VerifiedSources:
    """All reads verify original bytes, including scorer files without imports."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.lock = load_lock()
        self.verify()

    def raw(self, name: str) -> bytes:
        pin = self.lock["assets"][name]
        path = self.root / relative_path(name)
        if path.is_symlink() or not path.resolve().is_relative_to(self.root):
            raise ValueError(f"source asset escapes its directory: {name}")
        raw = path.read_bytes()
        if len(raw) != pin["bytes"] or sha256(raw) != pin["sha256"]:
            raise ValueError(f"source SHA-256 mismatch: {name}")
        return raw

    def records(self, name: str) -> list:
        raw = self.raw(name)
        if name.endswith(".gz"):
            raw = gzip.decompress(raw)
        return jsonl(raw)

    def verify(self) -> dict:
        for name in self.lock["assets"]:
            self.raw(name)
        return {"source_lock_sha256": LOCK_SHA256, "verified_assets": len(self.lock["assets"])}


def fetch_sources(destination: str | Path) -> dict:
    """Download into a *new* directory. Never import/evaluate downloaded code."""
    lock = load_lock()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name, pin in lock["assets"].items():
        with urlopen(pin["url"], timeout=30) as response:
            raw = response.read()
        if sha256(raw) != pin["sha256"] or len(raw) != pin["bytes"]:
            raise ValueError(f"download SHA-256 mismatch: {name}")
        path = destination / relative_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    return VerifiedSources(destination).verify()


def write_new(path: str | Path, value) -> str:
    raw = json_bytes(value) + b"\n"
    with Path(path).open("xb") as stream:
        stream.write(raw)
    return sha256(raw)
