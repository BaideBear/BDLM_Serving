"""Build token-free, same-cohort anchors on n164 before loading a checkpoint."""
from hashlib import sha256
import json
from pathlib import Path
from triple import archived, digest, KEYS, SIX

R = Path("/data1/project_data/gx-erqw-20261123/results")


def read(path, expected):
    b = path.read_bytes()
    assert sha256(b).hexdigest() == expected, path
    return b


def receipts(raw):
    return [r for l in raw.splitlines() if l.startswith(b"RECEIPT ")
            and (r := json.loads(l[8:]))["kind"] == "case"]


if __name__ == "__main__":
    a = R/"gemma-q128-live-agreement-a3-QM86IUzQ"
    raw = read(a/"raw.log", "5fde2deac39071ecea0127cad4a1aa30db49938ea848693cd97c2e3eec593792")
    refs = json.loads(read(a/"reference.json", "949212746eb79c82df03e0bd990a07019096091cd8f7bb177c1e2952b48eaba3"))
    rows = []
    for i, case, ref in zip(SIX, receipts(raw), refs, strict=True):
        assert case["exact_a3"] and case["index"] == ref["case"]["index"] == i
        assert all(case["arm"][k] == ref["case"]["live"][k] for k in KEYS)
        p = ref["prompt"]
        rows.append(dict(**archived(case, set(case["excluded"])), baseline=digest([case["arm"][k] for k in KEYS]),
                         input_sha=p["historical_live_input_sha256"], prompt_sha=digest(p["prompt_ids"]),
                         seed=p["seed"], task_id=p["task_id"], dataset=p["dataset"]))
    q32 = receipts(read(R/"gemma-q32-lastmiss-a3-g6O5gxK5/raw.log",
                        "7a6076a7cc172819801c78bb2c0a337c9ca6a7a279fe7494ac171a9c6b80c642"))
    assert all(x["controls_identical"] for x in q32)
    print(json.dumps(dict(profile="dense_stop_joint_verified_eos", archival_q128=rows,
                          q32_other_cohort=[archived(x, set(x["special"])) for x in q32],
                          cases=SIX, minimum_exposed_controls=2, deadline=1795915200,
                          assignment={"2":64, "3":128}), separators=(",", ":")))
