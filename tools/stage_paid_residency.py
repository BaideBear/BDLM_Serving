"""Stage a new frozen six-case treatment using the registered Q32/Q64 transport."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected number of occurrences: {old!r}")
    return text.replace(old, new)


def stage(parent, dest, adapter):
    parent, dest = parent.resolve(), dest.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    subprocess.run(["sha256sum", "--quiet", "-c", "distribution.sha256"], cwd=parent, check=True)
    dest.mkdir(mode=0o700)
    for name in ["bdlm_serving","benchmarks","experiments","receive_confirm.py","worker_pay.py",
                 "worker.sh","source.sha256","source.commit"]:
        src = parent/name
        if src.is_dir():
            shutil.copytree(src, dest/name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dest/name)
    reg = json.loads((parent/"registration.json").read_bytes())
    buf = (parent/"run_confirm.py").read_text()
    uuid = reg["lanes"]["A2"]["uuid"]
    buf = replace(buf, f'"{uuid}", 64)', f'"{uuid}", 128)')
    buf = replace(buf, "choices=(32, 64)", "choices=(32, 64, 128)")
    (dest/"run_residency.py").write_text(buf)
    shutil.copy2(adapter, dest/"paid_residency_screen.py")
    launcher = (parent/"launch-confirm.sh").read_text()
    launcher = replace(launcher, f"root={parent}", f"root={dest}")
    launcher = replace(launcher, "experiments run_confirm.py", "experiments run_residency.py paid_residency_screen.py")
    launcher = replace(launcher, "python -Bu run_confirm.py", "python -Bu paid_residency_screen.py run")
    launcher = replace(launcher, "python3 -Bu receive_confirm.py", "python3 -Bu paid_residency_screen.py receive")
    # The model hash is separate from the registered experiment adapter.
    (dest/"launch.sh").write_text(launcher)
    six = [7,13,25,33,55,71]
    lanes = {c:dict(reg["lanes"][c], cases=six, offer=q) for c,q in (("A1",32),("A0",64),("A2",128))}
    files = ["run_residency.py","receive_confirm.py","worker_pay.py","paid_residency_screen.py",
             "launch.sh","worker.sh","source.sha256","source.commit"]
    hashes = {n:sha256((dest/n).read_bytes()).hexdigest() for n in files}
    (dest/"registration.json").write_text(json.dumps(dict(lanes=lanes, cases=six, files=hashes,
        control="single fully resident head may sample paid unresolved rows",
        treatment="identical except residency requirement removed",
        gate="same physical Q on shared states; identical until first cold opportunity; no exposure requires identical full pair"),
        indent=2,sort_keys=True)+"\n")
    hashes["registration.json"] = sha256((dest/"registration.json").read_bytes()).hexdigest()
    (dest/"distribution.sha256").write_text("".join(f"{h}  {n}\n" for n,h in hashes.items()))
    subprocess.run(["sha256sum","--quiet","-c","source.sha256"],cwd=dest,check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("parent","dest","adapter"):
        ap.add_argument(n,type=Path)
    a = ap.parse_args()
    stage(a.parent,a.dest,a.adapter)
