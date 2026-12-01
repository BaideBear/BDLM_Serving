"""Seal the Q=B L envelope.  CPU only.  No output IDs or step traces in compact."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from .gemma_v5_b256 import B, Q, NUM, DEN, CLOSE, PROFILE, EOS, V5Error, need
from .gemma_v5_b256_l import OPEN, load_s, cohort

BILL = ("N", "F", "decoder_F", "encoder_F", "decoder_Q", "encoder_Q")


def file_sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_start(path):
    for line in Path(path).read_bytes().splitlines():
        if line.startswith(b'{"kind":"start"'):
            return json.loads(line)
    raise V5Error("missing L start receipt")


def read_cases(path):
    out = {}
    for line in Path(path).read_bytes().splitlines():
        if not line.startswith(b'{"kind":"case"'):
            continue
        r = json.loads(line)
        need(r["index"] not in out, "duplicate L case")
        out[r["index"]] = r
    need(sorted(out) == list(range(90)), "L panel is not the frozen 90")
    return out


def audit(l, s, start):
    stats = dict(opened_cases=0, no_open_cases=0, open_F=0, open_Q=0,
                 rebuild_F=0, rebuild_Q=0, discarded=0, ids_equal_open=0,
                 ids_equal_no_open=0, prefix_F=0)
    need(start["q"] == Q and tuple(start["p"]) == (NUM, DEN)
         and start["close"] is CLOSE and start.get("native_parent") is False
         and start.get("recomputes_s") is False,
         "L start receipt is not the frozen independent Q=B point")
    for i in range(90):
        r, a = l[i], s[i]
        need(r["input_sha"] == a["input_sha"] and r["seed"] == a["seed"],
             f"case {i} changed prompt/seed")
        need(r["open_Q"] == OPEN * r["open_F"], f"case {i} open Q mismatch")
        need(r["rebuild_Q"] == OPEN * r["rebuild_F"], f"case {i} rebuild Q mismatch")
        ordinary = r["decoder_F"] - r["open_F"] - r["rebuild_F"]
        need(ordinary >= 0 and r["decoder_Q"] == 256 * ordinary
             + OPEN * (r["open_F"] + r["rebuild_F"]), f"case {i} decoder Q mismatch")
        need(r["encoder_Q"] == B * r["encoder_F"] and r["F"] == r["decoder_F"] + r["encoder_F"],
             f"case {i} total bill mismatch")
        need(r["open_F"] == len(r["opened"]) and r["rebuild_F"] == len(r["promoted"]),
             f"case {i} call/ordinal count mismatch")
        need(sorted(r["opened"]) == sorted(set(r["promoted"]) | set(r["discarded"]))
             and not set(r["promoted"]) & set(r["discarded"]),
             f"case {i} open/promote/discard lifecycle mismatch")
        need(0 < r["prefix_F"] <= a["decoder_F"], f"case {i} bad S replay prefix")
        stats["open_F"] += r["open_F"]
        stats["open_Q"] += r["open_Q"]
        stats["rebuild_F"] += r["rebuild_F"]
        stats["rebuild_Q"] += r["rebuild_Q"]
        stats["discarded"] += len(r["discarded"])
        stats["prefix_F"] += r["prefix_F"]
        if r["open_F"] == 0:
            stats["no_open_cases"] += 1
            need(r["ids_equal"] and all(r[k] == a[k] for k in BILL),
                 f"case {i} no-open row is not the S receipt")
            stats["ids_equal_no_open"] += 1
        else:
            stats["opened_cases"] += 1
            stats["ids_equal_open"] += int(r["ids_equal"])
    need(stats["open_F"] and stats["rebuild_F"], "no OPEN32 or rebuild witnessed")
    return stats


def paired(l, s):
    out = []
    for i in range(90):
        r, a = l[i], s[i]
        out.append(dict(
            index=i, dataset=r["dataset"],
            S=dict(correct=a["correct"], N=a["N"], F=a["F"], decoder_Q=a["decoder_Q"]),
            L=dict(correct=r["correct"], N=r["N"], F=r["F"], decoder_Q=r["decoder_Q"]),
            ids_equal=r["ids_equal"], opened=r["opened"],
            promoted=r["promoted"], discarded=r["discarded"],
            prefix_F=r["prefix_F"]))
    return out


def compact(l, s, sources):
    rows = []
    for i in range(90):
        r, a = l[i], s[i]
        rows.append(dict(
            index=i, seed=r["seed"], dataset=r["dataset"], task_id=r["task_id"],
            input_sha=r["input_sha"], ids_sha=r["ids_sha"], correct=r["correct"],
            N=r["N"], F=r["F"], decoder_F=r["decoder_F"], encoder_F=r["encoder_F"],
            decoder_Q=r["decoder_Q"], encoder_Q=r["encoder_Q"],
            verify_D=r["verify_D"], origin=a["origin"],
            open_F=r["open_F"], open_Q=r["open_Q"],
            rebuild_F=r["rebuild_F"], rebuild_Q=r["rebuild_Q"],
            prefix_F=r["prefix_F"], opened=r["opened"], promoted=r["promoted"],
            discarded=r["discarded"], ids_equal=r["ids_equal"]))
    return dict(
        schema="gemma-v5-b256-l-compact-v1",
        q=Q, b=B, block_share=[NUM, DEN], open_rows=OPEN, close=CLOSE,
        profile=PROFILE,
        scope="same small-tier S mother plus independent OPEN32; no native parent",
        sources=sources,
        cohorts=dict(all90=cohort(rows), original30=cohort(rows[:30]),
                     new60=cohort(rows[30:]),
                     gsm8k=cohort([r for r in rows if r["dataset"] == "gsm8k"]),
                     math500=cohort([r for r in rows if r["dataset"] == "math500"]),
                     humaneval=cohort([r for r in rows if r["dataset"] == "humaneval"])),
        rows=rows)


def envelope(*, l_log, s_log, qualify_log, qualify_rc, run_rc,
             samples_sha256, scorer_sha256, math_verify, sources, s_sealed_sha):
    l = read_cases(l_log)
    s = load_s(s_log)
    start = read_start(l_log)
    stats = audit(l, s, start)
    return dict(
        schema="gemma-v5-b256-l-sealed-v1",
        status="pass",
        qualify_rc=qualify_rc,
        run_rc=run_rc,
        raw_sha256=file_sha(l_log),
        qualify_raw_sha256=file_sha(qualify_log) if qualify_log else None,
        s_raw_sha256=file_sha(s_log),
        s_sealed_sha256=s_sealed_sha,
        samples_sha256=samples_sha256,
        score_fixtures=dict(
            scorer_sha256=scorer_sha256,
            math_verify_version=math_verify,
            gsm8k_metric="numeric_exact_match",
            math500_metric="math_verify_0.8.0_last_box",
            humaneval=dict(metric="humaneval_base_pass1",
                           sandbox="bwrap --unshare-all; rlimits CPU5s/AS2GiB/FSIZE1MiB/NOFILE64",
                           timeout_seconds=10, env=["PATH=/usr/bin:/bin"]),
        ),
        l_stats=stats,
        s_l_paired=dict(
            cases=90,
            S_wins=sum(a["correct"] and not b["correct"] for a, b in zip(
                [s[i] for i in range(90)], [l[i] for i in range(90)])),
            L_wins=sum(b["correct"] and not a["correct"] for a, b in zip(
                [s[i] for i in range(90)], [l[i] for i in range(90)])),
            ties=sum(a["correct"] == b["correct"] for a, b in zip(
                [s[i] for i in range(90)], [l[i] for i in range(90)])),
            ids_equal=sum(l[i]["ids_equal"] for i in range(90)),
            per_case=paired(l, s),
        ),
        provenance=dict(
            q=Q, b=B, p=[NUM, DEN], open_rows=OPEN, close=CLOSE, profile=PROFILE,
            native_parent=False, recomputes_s=False,
            s_reuse="no-open cases copy the sealed S receipt; open cases replay only "
                    "the S prefix up to the first live OPEN",
            independent_open=True,
            no_residual_borrow="at Q=B the ordinary call already projects all 256 rows",
            rebuild="each promoted 32-row successor is rebuilt once in the new KV epoch",
        ),
        compact=compact(l, s, sources),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--l-log", type=Path, required=True)
    ap.add_argument("--s-log", type=Path, required=True)
    ap.add_argument("--qualify-log", type=Path)
    ap.add_argument("--qualify-rc", type=int, required=True)
    ap.add_argument("--run-rc", type=int, required=True)
    ap.add_argument("--samples-sha256", required=True)
    ap.add_argument("--scorer-sha256", required=True)
    ap.add_argument("--math-verify", default="0.8.0")
    ap.add_argument("--s-sealed-sha256", required=True)
    ap.add_argument("--source", action="append", metavar="NAME=PATH")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sources = {}
    for item in a.source or ():
        name, _, path = item.partition("=")
        need(name and path, f"bad --source {item!r}")
        sources[name] = file_sha(path)
    try:
        doc = envelope(l_log=a.l_log, s_log=a.s_log, qualify_log=a.qualify_log,
                       qualify_rc=a.qualify_rc, run_rc=a.run_rc,
                       samples_sha256=a.samples_sha256,
                       scorer_sha256=a.scorer_sha256, math_verify=a.math_verify,
                       sources=sources, s_sealed_sha=a.s_sealed_sha256)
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
