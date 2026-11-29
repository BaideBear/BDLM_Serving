"""Hard Q4 follow-up on the frozen H0 frontier-edit experiment stack."""
import inspect
from pathlib import Path
import sys
from types import FunctionType

BASE = Path("/data1/project_data/gx-erqw-20261123")
PARENT = "llada-q8-frontier08-paid-dirty-edit-h0-six-v1"
RUN = "llada-q4-frontier08-paid-dirty-edit-h0-six-v1"
sys.path.insert(0, str(BASE / "runtime" / PARENT))
import llada_ibs_eos_q8_paid_dirty_h0 as family

v2, g = family.v2, family.g
read, sha, need = family.read, family.sha, family.need
PREVIOUS = BASE / "results/llada-q64-frontier-m2t08-confirm84-v1/H0"
PREVIOUS_SHA = "9a516430d28774212a99151602dcc70384f737cd41c85c3acc3916b6d02be0b2"
ROOT = BASE / "results" / RUN


def registration():
    parent = BASE / "results" / PARENT / "registration.json"
    need(sha(parent) == "d135b360f3f6206fe6122b8c930a69426fc25f863cb53a792d0607d11b8c484b"
         and sha(PREVIOUS / "complete.json") == PREVIOUS_SHA, "predecessor changed")
    p = read(parent)
    reg = {k: p[k] for k in ("lane", "board", "gpu", "common", "source_dependencies", "indices",
                              "panel", "cap", "layers", "admission", "editing", "prefix_share", "open_at",
                              "frontier_sha256", "samples_sha256", "checkpoint_fingerprint", "scorer_sha256",
                              "native_refs_sha256")}
    need(all(sha(v2.ROOT / k) == v for k, v in reg["source_dependencies"].items())
         and sha(g.SAMPLES) == reg["samples_sha256"], "source or sample mismatch")
    return dict(reg, offer=4, frontier_width=4, schema=RUN, holder=read(PREVIOUS/"complete.json")["holder"],
                runner_sha=sha(Path(__file__)), parent_registration=sha(parent),
                scope="fresh H0 stock .8 vs paid dirty edit only; fixed six")


def bound(out):
    r = registration()
    need(out == ROOT and read(out / "registration.json") == r, "invalid registration")
    return r


def study_for(out, reg):
    s = v2.study_for(out, reg)
    s.Q = 4
    s.config = lambda: bound(out)
    return s


ns = dict(vars(v2), RUN=RUN, bound=bound, study_for=study_for)
ns["verify_pairs"] = FunctionType(v2.verify_pairs.__code__, ns)
audit = FunctionType(v2.audit_h0.__code__, ns)
source = inspect.getsource(v2.worker)
need(source.count("and q==16") == 1, "unknown worker revision")
exec(compile(source.replace("and q==16", "and q==4"), __file__, "exec"), ns)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "register":
        reg = registration()
        study_for(ROOT, reg)
        from experiments.t2t.serving_slots import shared_llada_worker
        import math_verify
        need(g.h0().holder() == reg["holder"], "not the expected H0 holder")
        ROOT.mkdir(mode=0o700)
        family.write(ROOT / "registration.json", reg)
    elif action == "guard":
        FunctionType(g.guard.__code__, dict(vars(g), bound=bound, audit=audit, PRIOR=PREVIOUS,
                                            PRIOR_SHA=PREVIOUS_SHA, __file__=__file__))(ROOT)
    elif action == "worker":
        ns["worker"](ROOT)
    elif action == "audit":
        audit(ROOT)
    else:
        raise SystemExit("register | guard | worker | audit")
