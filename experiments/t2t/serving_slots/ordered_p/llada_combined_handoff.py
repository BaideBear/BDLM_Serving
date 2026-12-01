"""Read-only n164 release gate; return 75 until the exact small lane has completed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def check(folder, lane, uuid):
    received = {}
    plan = None
    logs = sorted(folder.glob(f"{lane}.try*.log"), key=lambda p: int(p.name.split(".try")[1].split(".")[0]))
    for p in logs:
        with p.open("rb") as f:
            # Log may be accumulating; only newline-terminated JSON records count.
            def events():
                for line in f:
                    if line.endswith(b"\n") and line.startswith(b"{"):
                        yield json.loads(line)
            it = iter(events())
            reg = next(it, {})
            if not reg:
                continue
            need((reg["kind"], reg["protocol"], reg["lane"], reg["uuid"]) ==
                 ("registration", "llada-fixed-small-eos-release90-v1", lane, uuid), "wrong small lane")
            need(reg["runner"] == "f622dd56a64a8e885156c5add20af5b043af5a39b861bf48560879e8a4582b96"
                 and reg["candidate"] == "a8c0fd368ee589115163295f7130679aa86e26ef30b1b487656d94af87bd54a8",
                 "small source changed")
            keys = list(map(tuple, reg["plan"]))
            need(len(keys) == len(set(keys)) == 135 and (plan is None or keys == plan), "wrong small plan")
            plan = keys
            skip = set(map(tuple, reg["skip"]))
            need(skip <= set(received), "unverified skip")
            jobs = [k for k in plan if k not in skip]
            hashes = []
            done = False
            for e in it:
                kind = e["kind"]
                need(not done, "record after complete")
                if kind == "start":
                    need(e["uuid"] == uuid and not hashes, "wrong small start")
                elif kind == "case":
                    row = e["row"]
                    key = (row["q"], row["index"])
                    h = digest(row)
                    need(key == jobs[len(hashes)] and e["sha256"] == h and row["uuid"] == uuid
                         and row["lane"] == lane and received.get(key, h) == h, "bad small case")
                    received[key] = h
                    hashes.append(h)
                elif kind == "complete":
                    need(e["lane"] == lane and e["cases"] == hashes and len(hashes) == len(jobs)
                         and set(received) == set(plan), "incomplete small stream")
                    done = True
                else:
                    raise ValueError("unexpected small record")
            if done and p == logs[-1]:
                return True
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("lane", choices=("A2", "A3"))
    ap.add_argument("uuid")
    a = ap.parse_args()
    sys.exit(0 if check(a.folder, a.lane, a.uuid) else 75)
