"""Reconcile a completed A3 Q128 S/L stream; no model or CUDA."""
from collections import Counter
import csv
from hashlib import sha256
import gzip
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean
import sys

from . import q128_parent_gate as s
from .q128_parent_open import QUALIFICATION_INDICES, need
from .q128_parent_run import BOOT, GPU, check_prior_s


COHORTS = ("all90", "original30", "new60")
METRICS = ("cases", "correct", "N", "F", "decoder_Q", "macro_TPF", "pooled_TE")
MANIFEST_SHA = "2e67d12f5045d486d1676a4b9cd35718b0791ad1b2a3c81fdec86a27bd773e62"
SCORER_SHA = "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"


def metrics(cases):
    totals = {}
    for arm in ("S", "L"):
        rows = [r[arm] for r in cases]
        totals[arm] = dict(
            **{k: sum(r[k] for r in rows) for k in s.BILL},
            macro_TPF=mean(r["N"] / r["F"] for r in rows),
            pooled_TE=sum(r["N"] for r in rows) / sum(r["decoder_Q"] for r in rows),
        )
    return dict(**totals, cases=len(cases),
                wins=sum(not r["S"]["correct"] and r["L"]["correct"] for r in cases),
                losses=sum(r["S"]["correct"] and not r["L"]["correct"] for r in cases))


def audit(root, manifest):
    need((root / "exit").read_text().split() == ["0", "0"], "Worker or archive did not finish")
    lst = (root / "progress.log").read_bytes()
    lines = lst.splitlines()
    need(len(lines) > 2 and lines[0].startswith(b"event=worker_exec ")
         and lines[-1].startswith(b"event=worker_exit rc=0 "),
         "Missing worker identity or exit receipt")
    ordered = [json.loads(line) for line in lines if line.startswith(b'{"kind":"q128-L-')]
    need([r["kind"] for r in ordered] ==
         (["q128-L-loaded"] + ["q128-L-qualification-case"]*6 + ["q128-L-qualified"] +
          ["q128-L-case"]*90 + ["q128-L-complete"]), "Unexpected qualification/formal order or receipt count")
    proof, terminal = ordered[7], ordered[-1]
    need(tuple(r["i"] for r in ordered[1:7]) == QUALIFICATION_INDICES == tuple(proof["indices"])
         and proof["routes"] == ["drain", "sparse"] and proof["reordered_rebuild_F"] > 0,
         "Incomplete fixed-route or rebuild qualification")
    witnesses = [(r["i"], w) for r in ordered[1:7] if (w := r["witnesses"].get("drain"))]
    need(witnesses and all(w["tail_sampled_Q"] > 0 and 0 < w["head_Q"] < 128
                           and w["head_Q"] + w["tail_Q"] <= 128
                           and w["logits_max_delta"]["C"]["head"] == 0 for _, w in witnesses),
         "Missing actual causal drain lending")
    raw = (root / "s-evidence.json.gz").read_bytes()
    parent = json.loads(gzip.decompress(raw))
    reference = parent["reference"]
    prior_sha = s.seal.digest(parent["progress"].encode())
    need(s.seal.digest(s.seal.encoded(reference)) == s.REFERENCE_SHA
         and ordered[0]["prior_s_sha256"] == parent["prior_s_sha256"] == prior_sha
         and ordered[0]["gpu"] == GPU and lines[0].endswith(f"gpu={GPU}".encode())
         and lines[0].startswith(f"event=worker_exec pid={ordered[0]['pid']} ".encode()),
         "S provenance or A3 worker identity changed")
    check_prior_s(parent["progress"].encode(), parent["handoff"].encode(), reference)
    pid = ordered[0]["pid"]
    ident = re.fullmatch(rb"event=worker_identity pid=(\d+) start_ticks=(\d+) boot_id=([0-9a-f-]+)", lines[1])
    need(ident and int(ident[1]) == pid and ident[3].decode() == BOOT, "Missing PID start ticks")
    ticks = int(ident[2])
    exit_verify = (root / "exit-verify.log").read_text()
    exit_fields = re.fullmatch(
        rf"checked_at=(\S+) boot_id={BOOT} gpu={GPU} pid={pid} start_ticks={ticks} "
        r"status=(pid_absent|pid_reused) worker_not_in_compute=1 a3_compute_pids=([0-9 ]*)\n",
        exit_verify,
    )
    need(exit_fields and str(pid) not in exit_fields[3].split(), "Original worker still present or unverifiable")
    preflight = (root / "preflight.log").read_text()
    need("imports=ok scorer_fixture=pass scorable_failure=pass tmpdir=/tmp/" in preflight
         and f"scorer_sha256={SCORER_SHA}" in preflight, "Missing unchanged-scorer fixture")
    tasks = s.seal.read(manifest, MANIFEST_SHA)
    need(tasks["samples_sha256"] == s.seal.SAMPLE_SHA and len(tasks["samples"]) == 90, "Wrong frozen manifest")
    cases = ordered[8:-1]
    need(len(cases) == len(parent["stock"]) == len(tasks["samples"]) == 90, "Panel size changed")
    work = Counter()
    for i, (r, base, task) in enumerate(zip(cases, parent["stock"], tasks["samples"])):
        need(s.field_hashes(base) == reference["rows"][str(i)]["fields"]
             and (r["i"], base["i"], task["index"]) == (i, i, i)
             and r["seed"] == base["seed"] == task["seed"]
             and all(r[k] == task[k] for k in ("task_id", "dataset"))
             and r["input_sha256"] == base["input_sha256"] and all(r["S"][k] == base[k] for k in s.BILL),
             f"Unpaired or duplicate sample {i}")
        l, c = r["L"], r["counts"]
        groups = set(r["promoted"]) | set(r["discarded"])
        need(l["F"] == l["decoder_F"] + l["encoder_F"]
             and l["decoder_F"] == sum(v for k, v in c.items() if k.endswith("_F"))
             and l["decoder_Q"] == sum(c.get(k[:-2] + "_Q", 0) for k in c if k.endswith("_F"))
             and r["opened"] == sorted(groups) and len(groups) == len(r["promoted"]) + len(r["discarded"])
             and c.get("open32_F", 0) == len(r["opened"]) and c.get("open32_Q", 0) == 32*len(r["opened"])
             and 0 <= c["dirty_paid"] <= c["dirty_before"]
             and c.get("drain_tail_sampled_Q", 0) <= c.get("drain_tail_Q", 0)
             and c.get("sparse_tail_sampled_Q", 0) <= c.get("sparse_tail_Q", 0)
             and (r["opened"] or (r["ids_equal"] and r["S"] == l)), f"Wrong work or lifecycle at {i}")
        work.update(c)
        work.update(promoted=len(r["promoted"]), discarded=len(r["discarded"]),
                    exposed_tasks=bool(r["opened"]), changed_ids=not r["ids_equal"],
                    drain_lent_tasks=c.get("drain_tail_Q", 0) > 0,
                    drain_sampled_tasks=c.get("drain_tail_sampled_Q", 0) > 0)
    result = metrics(cases)
    need(terminal["status"] == "formal-complete" and terminal["cases"] == 90
         and all(terminal[k] == result[k] for k in ("wins", "losses"))
         and all(isclose(v, result[a][k], rel_tol=1e-12)
                 for a in ("S", "L") for k, v in terminal["arms"][a].items()),
         "Worker final summary disagrees with independent totals")
    cohorts = dict(all90=result, original30=metrics(cases[:30]), new60=metrics(cases[30:]))
    return dict(schema="gemma-q128-open32-verified-v2", status="verified", model="gemma", q=128, p=[1, 4],
                policy="open32+sparse-and-drain", cohorts=cohorts,
                datasets={d: metrics([r for r in cases if r["dataset"] == d])
                          for d in sorted({r["dataset"] for r in cases})},
                qualification=proof, drain_witnesses={i: w for i, w in witnesses}, work=work,
                stream_sha256=sha256(lst).hexdigest(), stream_bytes=len(lst), s_evidence_sha256=sha256(raw).hexdigest(),
                prior_s_stream_sha256=prior_sha, reference_sha256=s.REFERENCE_SHA,
                archive_path=str(root), gpu=GPU, worker_pid=pid, worker_start_ticks=ticks,
                manifest_sha256=MANIFEST_SHA, scorer_sha256=SCORER_SHA,
                exit_codes=dict(worker=0, archive=0), exit_verification=exit_verify.strip(),
                worker_start=lines[0].decode(), worker_exit=lines[-1].decode())


def write_summary(result, out):
    rows = [(g, arm, dict(result["cohorts"][g][arm], cases=result["cohorts"][g]["cases"]))
            for g in COHORTS for arm in ("S", "L")]
    with (out / "gemma-q128-open32-cohorts.csv").open("x", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("cohort", "arm", *METRICS))
        writer.writerows((g, arm, *(r[k] for k in METRICS)) for g, arm, r in rows)
    with (out / "gemma-q128-open32-summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    with (out / "gemma-q128-open32-brief.md").open("x") as f:
        print("# Gemma Q128 OPEN32: A3 sealed S/L report\n", file=f)
        print("Q128, p=1/4. S = stock; L = OPEN32 with residual sparse and drain lending.\n", file=f)
        print("| Cohort | Arm | cases | correct | N | F | decoder_Q | macro_TPF | pooled_TE |", file=f)
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|", file=f)
        for g, arm, r in rows:
            print(f"| {g} | {arm} | {r['cases']} | {r['correct']} | {r['N']} | {r['F']} | {r['decoder_Q']} | "
                  f"{r['macro_TPF']:.6f} | {r['pooled_TE']:.4%} |", file=f)
        print("\nF includes generation encoder forwards. Diagnostic forwards and prompt prefill are excluded.", file=f)
        print("TPF = mean per case of N/F. TE = sum(N)/sum(decoder_Q). CSV uses the TE ratio.\n", file=f)
        q, w = result["qualification"], result["work"]
        print(f"Both routes passed fixed-shape causality; qualification saw {q['reordered_rebuild_F']} "
              f"dirty-first reorders in {q['rebuild_F']} rebuild calls. Formal L lent {w['drain_tail_Q']} "
              f"drain rows and sampled {w['drain_tail_sampled_Q']} of them. Each paid decoder step was checked "
              "for unique physical positions and correct debt transitions.\n", file=f)
        print(f"Archive: `{result['archive_path']}`. Worker PID `{result['worker_pid']}` "
              f"(start ticks `{result['worker_start_ticks']}`), worker and archive exit codes `0 0`. "
              "All 90 case identities, seeds and input hashes were reconciled.\n",
              file=f)
        print(f"Exit verification: `{result['exit_verification']}`.\n", file=f)
        print(f"`progress.log`: {result['stream_bytes']} bytes; SHA-256 `{result['stream_sha256']}`.", file=f)


if __name__ == "__main__":
    args = [Path(p) for p in sys.argv[1:]]
    summary = audit(*args[:2])
    if len(args) == 3:
        write_summary(summary, args[2])
    else:
        print(json.dumps(summary, sort_keys=True, indent=2))
