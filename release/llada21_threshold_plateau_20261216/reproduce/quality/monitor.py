"""Mirror accepted threshold-plateau ledgers without taking resources from the GPU runs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile


HERE=Path(__file__).resolve().parent
STAGES={
    "n164":"/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/threshold-plateau-quality-20261216-v1",
    "n33":"/data0/gs/mixedq-n33-20261209/runs/threshold-plateau-quality-20261216-v1",
}
REMOTE=r"""
from pathlib import Path
import json,sys,tarfile

stage=Path(sys.argv[1])
already=set(sys.argv[3:])
accepted,failed={},{}
for marker in sorted((stage/"results").glob("*.exit")):
    if ".smoke" in marker.name: continue
    case=marker.stem.split(".retry",1)[0]
    arm=marker.with_suffix("")
    evidence=arm/"evaluation/quality-evidence.json"
    if marker.read_text().strip()=="0":
        if evidence.is_file():
            if case in accepted: raise ValueError("duplicate accepted case: "+case)
            accepted[case]=arm
        else:
            failed.setdefault(case,[]).append([arm.name,0,"missing quality-evidence.json"])
    else:
        log=(arm/"run.log") if (arm/"run.log").is_file() else marker.with_suffix(".log")
        tail=[]
        if log.is_file():
            with log.open("rb") as stream:
                size=stream.seek(0,2)
                stream.seek(max(0,size-1800))
                tail=stream.read().decode(errors="replace").splitlines()
        failed.setdefault(case,[]).append([arm.name,int(marker.read_text()),tail[-1] if tail else ""])
if sys.argv[2]=="collect":
    with tarfile.open(mode="w|gz",fileobj=sys.stdout.buffer) as bundle:
        for case,arm in accepted.items():
            if case in already: continue
            names=["first-pass.jsonl","quality-evidence.json","engine.json","decode-policy.json",
                   "joint-threshold.json","summary.json","receipt.json","physical-ledger-summary.json"]
            root=arm/"evaluation"
            for name in names:
                file=root/name
                if file.is_file():
                    bundle.add(file,case+"/"+name,recursive=False)
            for name in ("handoff.json","gpu.uuid"):
                file=arm/name
                if file.is_file():
                    bundle.add(file,case+"/"+name,recursive=False)
    sys.exit(0)

lanes={}
for file in sorted((stage/"lanes").glob("dispatch-*.pid")):
    label=file.stem
    log=file.with_suffix(".log")
    if log.is_file():
        with log.open("rb") as stream:
            size=stream.seek(0,2)
            stream.seek(max(0,size-1400))
            lines=stream.read().decode(errors="replace").splitlines()
    else:
        lines=[]
    stamp=file.with_suffix(".exit")
    lanes[label]={"pid":int(file.read_text()),"exit":int(stamp.read_text()) if stamp.exists() else None,
                  "last":lines[-3:]}
print(json.dumps({"accepted":sorted(accepted),"failed":{k:v for k,v in failed.items() if k not in accepted},"lanes":lanes}))
"""


def fetch(host, collect):
    directory=HERE/"ledgers"/host
    already=sorted(p.parent.name for p in directory.glob("*/quality-evidence.json") if (p.parent/"first-pass.jsonl").is_file())
    cmd=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8",host,
         "python3 -B - "+STAGES[host]+(" collect "+" ".join(already) if collect else " status")]
    for _ in range(2):
        reply=subprocess.run(cmd,input=REMOTE.encode(),capture_output=True,timeout=90)
        if reply.returncode!=255:
            break
    if reply.returncode:
        raise RuntimeError(reply.stderr.decode(errors="replace"))
    if not collect:
        return json.loads(reply.stdout)
    mirrored=set()
    with tarfile.open(fileobj=io.BytesIO(reply.stdout),mode="r:gz") as bundle:
        for member in bundle:
            entry=PurePosixPath(member.name)
            assert len(entry.parts)==2 and member.isfile() and not entry.is_absolute() and ".." not in entry.parts
            target=directory.joinpath(*entry.parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            stream=bundle.extractfile(member)
            assert stream is not None
            target.write_bytes(stream.read())
            mirrored.add(entry.parts[0])
    return {"collected":sorted(mirrored)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect",action="store_true")
    args=p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={host:pool.submit(fetch,host,args.collect) for host in STAGES}
    result={}
    for host,future in futures.items():
        try:
            result[host]=future.result()
        except (RuntimeError,subprocess.TimeoutExpired) as exc:
            result[host]={"error":str(exc)}
    path=HERE/("last-collection.json" if args.collect else "last-status.json")
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(path.read_text(),end="")


if __name__=="__main__":
    main()
