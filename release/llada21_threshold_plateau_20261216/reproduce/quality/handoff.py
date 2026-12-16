"""Use the established n164 holder transaction for one registered quality run."""

from functools import partial
from importlib import import_module
from pathlib import Path
import sys


def main():
    gpu,python,output,timeout,*arguments=sys.argv[1:]
    assert gpu in ("0","4")
    guard=import_module("experiments.sdar-serving.gpu_handoff")
    script=Path(__file__).with_name("run_case.py").resolve(strict=True)

    def child(kind,device,dest,argv):
        assert kind=="paper_quality" and argv==arguments
        return ["-B","-u",str(script),*argv,"--gpu",str(device),"--gpu-uuid",guard.UUID[device],
                "--output",str(dest/"evaluation")]

    guard.ENTRIES["paper_quality"]=script.name
    guard.child_args=child
    sys.path.insert(0,str(guard.HERE.parent/"gemma-serving"))
    holder=import_module("optimus_gemma_smoke_handoff")
    holder.Handoff=partial(holder.Handoff,interval=3.0)
    guard.main(["paper_quality","--execute","--gpu",gpu,"--python",python,"--run-dir",output,
                "--timeout",timeout,"--",*arguments])


if __name__=="__main__":
    main()
