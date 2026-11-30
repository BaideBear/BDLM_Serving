import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import pytest


SCRIPT = (Path(__file__).resolve().parents[1] / "experiments/t2t/serving_slots"
          / "response90/llada_sync_once.sh")


@pytest.mark.skipif(not shutil.which("sha256sum"), reason="cluster uses GNU sha256sum")
def test_relay_drains_batch_and_preserves_collisions(tmp_path):
    # Model SSH's read-ahead, including when the remote command only reads a file.
    shim = tmp_path / "ssh"
    shim.write_text('''#!/usr/bin/env python3
import os, sys, subprocess
args = sys.argv[1:]
while args[0] in ("-o", "-S"):
    args = args[2:]
host, args = args[0], args[1:]
body = sys.stdin.buffer.read()
def local(s):
    return s.replace("/dev/shm/", os.environ["FIXTURE"]+"/src/").replace(
        "/data1/gx/BDLM_Serving/results/run", os.environ["FIXTURE"]+"/dst")
if args[0] == "bash":
    p = subprocess.run([local(a) for a in args], input=body, stdout=subprocess.PIPE)
    sys.stdout.buffer.write(p.stdout.replace((os.environ["FIXTURE"]+"/src/").encode(), b"/dev/shm/"))
else:
    p = subprocess.run(["bash", "-c", local(" ".join(args))], input=body)
sys.exit(p.returncode)
''')
    shim.chmod(0o700)
    a = tmp_path / "src/response90/A2/formal/native"
    b = tmp_path / "src/response90/A3/formal/uniform"
    d = tmp_path / "dst"
    for folder in (a, b, d / "native"):
        folder.mkdir(parents=True)
    done = b'{"kind":"end","done":true}\n'
    (d / "native/00.jsonl").write_bytes(b"registered\n" + done)
    conflict = b"other revision\n" + done
    (a / "00.jsonl").write_bytes(conflict)
    (a / "01.jsonl").write_bytes(done)
    (a / "02.jsonl").write_bytes(done)
    (a / "03.jsonl").write_bytes(b'{"kind":"decision"}\n')
    (b / "00.jsonl").write_bytes(done)
    result = subprocess.run(
        ["bash", str(SCRIPT), "response90/A2", "response90/A3",
         "/data1/gx/BDLM_Serving/results/run"], input=b"", capture_output=True, check=True,
        env={**os.environ, "PATH": str(tmp_path) + ":" + os.environ["PATH"],
             "FIXTURE": str(tmp_path), "RESPONSE90_SSH_SOCKET": ""})
    assert result.stdout.strip() == b"copied=4"
    assert sorted(p.name for p in a.iterdir()) == ["03.jsonl"]
    assert not list(b.iterdir())
    assert (d / "native/00.jsonl").read_bytes() == b"registered\n" + done
    key = hashlib.sha256(conflict).hexdigest()
    assert (d / "receipts/hash-conflicts" / key / "native/00.jsonl").read_bytes() == conflict
    for rel in ("native/01.jsonl", "native/02.jsonl", "uniform/00.jsonl"):
        assert (d / rel).read_bytes() == done
    assert not list(d.rglob("*.partial.*"))
    # A repair is a different run: even a closed file is private until the
    # qualification marker exists, and the old canonical root is forbidden.
    staged = tmp_path/"src/response90/A3/formal-v2/native"
    staged.mkdir(parents=True)
    (staged/"04.jsonl").write_bytes(done)
    base = ["bash", str(SCRIPT), "response90/A3", "response90/A3"]
    env = {**os.environ, "PATH": str(tmp_path) + ":" + os.environ["PATH"],
           "FIXTURE": str(tmp_path), "RESPONSE90_SSH_SOCKET": "",
           "RESPONSE90_ARCHIVE_SUBDIR": "formal-v2"}
    assert subprocess.run(base, env=env, capture_output=True).returncode != 0
    for permitted in (False, True):
        if permitted:
            (tmp_path/"src/response90/A3/Q64_VALIDATED").touch()
        proc = subprocess.run(base+["/data1/gx/BDLM_Serving/results/run"], env=env,
                              input=b"", capture_output=True, check=True)
        assert proc.stdout.strip() == (b"copied=1" if permitted else b"copied=0")
        assert (d/"native/04.jsonl").exists() == permitted
        assert (staged/"04.jsonl").exists() != permitted
