"""Seal the Gemma Q256 v5 boundary-only D envelope.  CPU only."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from .gemma_v5_b256 import B, Q, NUM, DEN, CLOSE, PROFILE, V5Error, need, digest
from .gemma_v5_b256_l import OPEN, cohort, load_s
from .gemma_boundary256 import (
    A3_UUID, COMPACT_SCHEMA, PROTOCOL, SEALED_SCHEMA, file_sha,
)

BILL = ("N", "F", "decoder_F", "encoder_F", "decoder_Q", "encoder_Q")


def read_kind(path, kind):
    out = []
    for line in Path(path).read_bytes().splitlines():
        if line.startswith(f'{{"kind":"{kind}"'.encode()):
            out.append(json.loads(line))
    return out


def read_one(path, kind):
    rows = read_kind(path, kind)
    need(len(rows) == 1, f"expected one {kind} receipt")
    return rows[0]


def read_cases(path):
    out = {}
    for r in read_kind(path, "case"):
        need(r["index"] not in out, "duplicate D case")
        out[r["index"]] = r
    need(sorted(out) == list(range(90)), "D panel is not the frozen 90")
    return out


def audit(d, s, start, complete, reg, qualified):
    stats = dict(opened_cases=0, no_open_cases=0, open_F=0, open_Q=0,
                 prefix_F=0, ids_equal_open=0, ids_equal_no_open=0,
                 boundary_ordinals=0)
    need(start.get("mode") == "run" and start.get("gpu") == A3_UUID
         and start.get("registration_sha") == digest(reg)
         and (start.get("q"), start.get("b"), tuple(start.get("p", ())),
              start.get("close"), start.get("profile"), start.get("open_rows"))
         == (Q, B, (NUM, DEN), CLOSE, PROFILE, OPEN)
         and start.get("boundary_only") is True
         and start.get("threshold_search") is False
         and start.get("scorer_tmp") == reg.get("scorer_tmp")
         and (start.get("scorer_smoke") or {}).get("metric") == "humaneval_base_pass1"
         and complete.get("cases") == 90
         and complete.get("registration_sha") == digest(reg)
         and complete.get("boundary_only") is True
         and complete.get("recomputes_s") is False,
         "D start receipt is not the registered boundary-only point")
    need(qualified.get("opened_cases", 0) > 0 and qualified.get("no_open_cases", 0) > 0,
         "qualification did not witness both boundary and S-reuse branches")
    need(start.get("s_log_sha") == reg["s_log_sha256"]
         and start.get("samples_sha") == reg["samples_sha256"],
         "D start lost the frozen S/samples binding")
    for i in range(90):
        r, a = d[i], s[i]
        need(r["input_sha"] == a["input_sha"] and r["seed"] == a["seed"],
             f"case {i} changed prompt/seed")
        need(r["open_Q"] == OPEN * r["open_F"], f"case {i} open Q mismatch")
        need(r["rebuild_F"] == r["rebuild_Q"] == 0, f"case {i} D rebuilt")
        ordinary = r["decoder_F"] - r["open_F"]
        need(ordinary >= 0 and r["decoder_Q"] == Q * ordinary + OPEN * r["open_F"],
             f"case {i} decoder Q mismatch")
        need(r["encoder_Q"] == B * r["encoder_F"]
             and r["F"] == r["decoder_F"] + r["encoder_F"],
             f"case {i} total bill mismatch")
        need(r["open_F"] == len(r["opened"]) == len(set(r["opened"])),
             f"case {i} open/ordinal count mismatch")
        need(r["promoted"] == [] and r["discarded"] == [],
             f"case {i} D opened or discarded a successor")
        need(0 < r["prefix_F"] <= a["decoder_F"], f"case {i} bad S replay prefix")
        for base in r["opened"]:
            need(type(base) is int and base > a["origin"]
                 and (base - a["origin"]) % B == 0,
                 f"case {i} boundary OPEN is not block aligned")
            stats["boundary_ordinals"] += 1
        stats["open_F"] += r["open_F"]
        stats["open_Q"] += r["open_Q"]
        stats["prefix_F"] += r["prefix_F"]
        if r["open_F"] == 0:
            stats["no_open_cases"] += 1
            need(r["ids_equal"] and all(r[k] == a[k] for k in BILL),
                 f"case {i} no-boundary row is not the S receipt")
            stats["ids_equal_no_open"] += 1
        else:
            stats["opened_cases"] += 1
            stats["ids_equal_open"] += int(r["ids_equal"])
    need(stats["open_F"] > 0 and stats["no_open_cases"] > 0,
         "formal panel did not measure both branches")
    return stats


def paired(d, s):
    out = []
    for i in range(90):
        r, a = d[i], s[i]
        out.append(dict(
            index=i, dataset=r["dataset"],
            S=dict(correct=a["correct"], N=a["N"], F=a["F"], decoder_Q=a["decoder_Q"]),
            D=dict(correct=r["correct"], N=r["N"], F=r["F"], decoder_Q=r["decoder_Q"]),
            ids_equal=r["ids_equal"], opened=r["opened"], prefix_F=r["prefix_F"],
        ))
    return out


def compact(d, s, sources, reg, stats):
    rows = []
    for i in range(90):
        r, a = d[i], s[i]
        rows.append(dict(
            index=i, seed=r["seed"], dataset=r["dataset"], task_id=r["task_id"],
            input_sha=r["input_sha"], ids_sha=r["ids_sha"], correct=r["correct"],
            N=r["N"], F=r["F"], decoder_F=r["decoder_F"], encoder_F=r["encoder_F"],
            decoder_Q=r["decoder_Q"], encoder_Q=r["encoder_Q"],
            verify_D=r["verify_D"], origin=a["origin"],
            open_F=r["open_F"], open_Q=r["open_Q"],
            rebuild_F=0, rebuild_Q=0, prefix_F=r["prefix_F"],
            opened=r["opened"], promoted=[], discarded=[], ids_equal=r["ids_equal"]))
    return dict(
        schema=COMPACT_SCHEMA, q=Q, b=B, block_share=[NUM, DEN],
        open_rows=OPEN, close=CLOSE, profile=PROFILE,
        boundary_only=True, threshold_search=False,
        scope="frozen small-tier S mother plus one 32-row boundary-only OPEN",
        sources=sources, registration_sha=digest(reg),
        equivalent_scan=reg.get("equivalent_scan"),
        stats=stats,
        cohorts=dict(all90=cohort(rows), original30=cohort(rows[:30]),
                     new60=cohort(rows[30:]),
                     gsm8k=cohort([r for r in rows if r["dataset"] == "gsm8k"]),
                     math500=cohort([r for r in rows if r["dataset"] == "math500"]),
                     humaneval=cohort([r for r in rows if r["dataset"] == "humaneval"])),
        rows=rows)


def envelope(*, run_log, qualify_log, s_log, registration, samples_sha256,
             scorer_sha256, math_verify, sources, s_sealed_sha, run_rc, qualify_rc):
    reg = json.loads(Path(registration).read_text())
    d = read_cases(run_log)
    s = load_s(s_log)
    start = read_one(run_log, "start")
    complete = read_one(run_log, "complete")
    qualified = read_one(qualify_log, "qualified")
    stats = audit(d, s, start, complete, reg, qualified)
    return dict(
        schema=SEALED_SCHEMA,
        status="pass",
        qualify_rc=qualify_rc,
        run_rc=run_rc,
        raw_sha256=file_sha(run_log),
        qualify_raw_sha256=file_sha(qualify_log),
        s_raw_sha256=file_sha(s_log),
        s_sealed_sha256=s_sealed_sha,
        samples_sha256=samples_sha256,
        source=sources,
        registration_sha256=digest(reg),
        score_fixtures=dict(
            scorer_sha256=scorer_sha256,
            math_verify_version=math_verify,
            gsm8k_metric="numeric_exact_match",
            math500_metric="math_verify_0.8.0_last_box",
            humaneval=dict(metric="humaneval_base_pass1",
                           sandbox="bwrap --unshare-all; rlimits CPU5s/AS2GiB/FSIZE1MiB/NOFILE64",
                           timeout_seconds=10, env=["PATH=/usr/bin:/bin"]),
        ),
        d_stats=stats,
        s_d_paired=dict(
            cases=90,
            S_wins=sum(a["correct"] and not b["correct"] for a, b in zip(
                [s[i] for i in range(90)], [d[i] for i in range(90)])),
            D_wins=sum(b["correct"] and not a["correct"] for a, b in zip(
                [s[i] for i in range(90)], [d[i] for i in range(90)])),
            ties=sum(a["correct"] == b["correct"] for i, (a, b) in enumerate(zip(
                [s[i] for i in range(90)], [d[i] for i in range(90)]))),
            ids_equal=sum(d[i]["ids_equal"] for i in range(90)),
            per_case=paired(d, s),
        ),
        provenance=dict(
            q=Q, b=B, p=[NUM, DEN], open_rows=OPEN, close=CLOSE, profile=PROFILE,
            boundary_only=True, threshold_search=False, independent_open=True,
            no_successor_open=True, no_rebuild=True,
            s_reuse="zero-boundary cases copy the sealed S receipt exactly; "
                    "boundary cases replay the S prefix to the first committed head",
        ),
        compact=compact(d, s, sources, reg, stats),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-log", type=Path, required=True)
    ap.add_argument("--qualify-log", type=Path, required=True)
    ap.add_argument("--s-log", type=Path, required=True)
    ap.add_argument("--registration", type=Path, required=True)
    ap.add_argument("--samples-sha256", required=True)
    ap.add_argument("--scorer-sha256", required=True)
    ap.add_argument("--math-verify", default="0.8.0")
    ap.add_argument("--s-sealed-sha256", required=True)
    ap.add_argument("--run-rc", type=int, required=True)
    ap.add_argument("--qualify-rc", type=int, required=True)
    ap.add_argument("--source", action="append", metavar="NAME=PATH")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sources = {}
    for item in a.source or ():
        name, _, path = item.partition("=")
        need(name and path, f"bad --source {item!r}")
        sources[name] = file_sha(path)
    try:
        doc = envelope(run_log=a.run_log, qualify_log=a.qualify_log, s_log=a.s_log,
                       registration=a.registration, samples_sha256=a.samples_sha256,
                       scorer_sha256=a.scorer_sha256, math_verify=a.math_verify,
                       sources=sources, s_sealed_sha=a.s_sealed_sha256,
                       run_rc=a.run_rc, qualify_rc=a.qualify_rc)
    except V5Error as exc:
        print(json.dumps(dict(status="fail", error=str(exc))), file=sys.stderr)
        return 2
    a.out.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":"),
                                allow_nan=False) + "\n")
    print(json.dumps(dict(status=doc["status"],
                          cases=doc["compact"]["cohorts"]["all90"]["cases"],
                          out=str(a.out), sha256=file_sha(a.out))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
