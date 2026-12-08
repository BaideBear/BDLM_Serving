"""Accept only completed fixed-budget cells with the exact benchmark roster."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def verify(model, arm, workload, dest):
    workload = Path(workload)
    dest = Path(dest)
    raw_manifest = workload.read_bytes()
    samples = json.loads(raw_manifest)["samples"]
    if model == "sdar":
        entry = dest / "bs64"
        if not read(entry / "handoff.json")["holder_restored"]:
            raise ValueError("SDAR holder not restored")
        run = entry / "sdar-gsm"
        receipt = read(run / "receipt.json")
        if receipt["decode"]["token"] != "argmax" or receipt["decode"]["t2t"]:
            raise ValueError("wrong SDAR decoding")
        workload_sha = receipt["caliber"]["workload_sha256"]
        batch, cap = receipt["batch"], receipt["cap"]
    elif model == "llada":
        entry = dest / "b64"
        restore = Path(str(dest) + ".launch.log").read_text()
        if "restored holder" not in restore or (dest / "b64.exit").read_text().strip() != "0":
            raise ValueError("LLaDA holder restoration or process exit unverified")
        run = entry / "n64"
        receipt = read(run / "1-tuned_decoder_moe/summary.json")
        workload_sha = receipt["_llada_gsm_audit"]["workload_sha256"]
        batch = receipt["_llada_gsm_audit"]["batch"]
        cap = read(entry / "gsm-plan.json")["cap"]
    else:
        raise ValueError(f"unknown model {model}")
    expected_sha = sha256(raw_manifest).hexdigest()
    canonical_samples = [
        {**{k: row[k] for k in ("task_id", "prompt", "reference", "seed")}, "index": i}
        for i, row in enumerate(samples)
    ]
    payload_sha = sha256(json.dumps(canonical_samples, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False).encode()).hexdigest()
    if workload_sha != payload_sha:
        raise ValueError("workload hash changed")
    ledger = receipt["fixed_quality"]
    joint = arm == "q32-2b"
    if (receipt["status"] != "complete" or batch != 64 or cap != 512 or ledger["arm"] != arm
            or ledger["allows_joint"] != joint
            or bool(ledger["joint_requests"]) != joint):
        raise ValueError(f"fixed-budget execution not witnessed: {ledger!r}")
    raw = (run / "outputs.jsonl").read_bytes()
    rows = sorted((json.loads(line) for line in raw.splitlines()), key=lambda row: row["ordinal"])
    expected = [(i, sample["task_id"]) for i, sample in enumerate(samples)]
    actual = [(r["ordinal"], r["task_id"]) for r in rows if r["first_pass"]]
    if (actual != expected or len(rows) != ledger["requests"]
            or len({r["ordinal"] for r in rows}) != len(rows)
            or any(r.get("max_new_tokens", cap) != cap or not isinstance(r["output_ids"], list)
                   or len(r["output_ids"]) > cap for r in rows)):
        raise ValueError("the first-pass output roster differs from the manifest")
    return dict(schema="fixed-quality-cell-v1", model=model, arm=arm, batch=64, cap=512,
                manifest_sha256=expected_sha, outputs_sha256=sha256(raw).hexdigest(),
                outputs=str(run / "outputs.jsonl"), unique=len(samples), ledger=ledger)


if __name__ == "__main__":
    model, arm, workload, dest = sys.argv[1:]
    result = verify(model, arm, workload, dest)
    path = Path(dest + ".verified.json")
    temp = path.with_suffix(".pending")
    payload = json.dumps(result, sort_keys=True) + "\n"
    temp.write_text(payload)
    temp.replace(path)
    print(payload, end="")
