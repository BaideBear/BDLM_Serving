"""Reconstruct a missing transport receipt, never an original process exit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(lane):
    start = json.loads((lane/"started.json").read_bytes())
    cases = start["cases"]
    if start["skip"] or len(set(cases)) != len(cases):
        raise ValueError("not a complete fresh lane")
    script = lane.parent/"receive_confirm.py"
    registration = json.loads((lane.parent/"registration.json").read_bytes())
    if (registration["files"][script.name] != digest(script) or
            registration["lanes"][start["card"]]["cases"] != cases):
        raise ValueError("unregistered receiver or panel")
    with tempfile.TemporaryDirectory(dir=lane.parent) as tmp:
        dst = Path(tmp)
        # Same parent directory as the original lane: receiver resolves worker_pay there.
        with subprocess.Popen([sys.executable, "-B", str(script), str(dst), start["card"], ""],
                              stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as p:
            def emit(x):
                p.stdin.write(json.dumps(x, separators=(",", ":"), allow_nan=False).encode() + b"\n")
            emit(start)
            emit({"kind": "loaded", "q": start["q"]})
            for j, i in enumerate(cases):
                for arm in ("control", "treatment")[::1 if j % 2 == 0 else -1]:
                    raw = json.loads((lane/f"{i:02}-{arm}.json").read_bytes())
                    emit(dict(kind="raw", index=i, arm=arm, raw=raw))
                emit(dict(kind="case", index=i))
            emit(dict(kind="end", arms=2*len(cases), done=len(cases), skipped=0))
            p.stdin.close()
            if p.wait() != 0:
                raise ValueError("receiver replay failed")
        hashes = {}
        for path in sorted(dst.iterdir()):
            h = digest(path)
            if h != digest(lane/path.name):
                raise ValueError(f"replay differs: {path.name}")
            hashes[path.name] = h
        if len(hashes) != 3*len(cases)+3:
            raise ValueError("incomplete replay")
    return dict(schema="paid-receiver-replay-v1", original_pipeline_exit=None,
                receiver_replay_exit=0, receiver_sha256=digest(script), files=hashes,
                registration_sha256=digest(lane.parent/"registration.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lane", type=Path)
    print(json.dumps(replay(ap.parse_args().lane.resolve()), indent=2, sort_keys=True))
