"""Account for unused decoder rows on frozen Gemma S, without running a model."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from . import freeze_s as s
from .gemma_q32_mother import FREEZE, inventory


def add_call(c, q, width):
    s.check(0 < width <= q, "Invalid S decoder width")
    c.update(decoder_F=1, offered=q, selected=width, unused=q-width,
             underfilled_F=int(width < q))


def account(q, positions, out):
    """The first call starts at the cold head's first absolute position."""
    s.check(positions and len(positions) == out["decoder_F"], "Decoder tape length")
    origin = positions[0][0]
    s.check(positions[0] == list(range(origin, origin+q)), "Cold block origin")
    last = out["encoder_F"]  # generation encoders only; prefill is not present
    c = defaultdict(Counter)
    seen = []
    for rows in positions:
        s.check(rows and rows == sorted(set(rows)), "Invalid S positions")
        b = (rows[0]-origin)//256
        s.check(0 <= b <= last and (rows[-1]-origin)//256 == b, "Cross-block S call")
        if not seen or seen[-1] != b:
            seen.append(b)
        add_call(c["all"], q, len(rows))
        add_call(c["final_block" if b == last else "continued_blocks"], q, len(rows))
    s.check(seen == list(range(last+1)) and c["all"]["selected"] == out["decoder_Q"]
            and out["F"] == last + len(positions), "Decoder/encoder bills or block order")
    return c


def phases(q, steps):
    """Previous-sample mask gate only; archived stock S lacks live sampled EOS IDs."""
    c = defaultdict(Counter)
    last = steps[-1]["ordinal"]
    seen = set()
    for j, e in enumerate(steps):
        b, route = e["ordinal"], e["route"]
        add_call(c["route_"+route], q, e["q"])
        if j and e["ordinal"] == steps[j-1]["ordinal"] and steps[j-1]["sampled_absolute"]:
            if 0 < 4*e["head_mask_before"] <= 256 and b+1 < 2048//256:
                seen.add(b)
        # With an OPEN after the first eligible sample, later calls in that
        # same head are possible overlap opportunities on the unchanged S path.
        if b in seen:
            add_call(c["post_signal_"+route], q, e["q"])
            if b < last:
                add_call(c["post_signal_continued_"+route], q, e["q"])
    c["mask_gate"].update(blocks=len(seen), continued_blocks=sum(b < last for b in seen),
                          cases=int(bool(seen)))
    return c


Q128_ARCHIVE = "gemma-live-q128-close-prefix-confirm84-v1"
Q128_SHA = "4ade4ef8e01c4942ef4c27488589d6618a012742750cb7fba1437e7771990ef2"


def raw128(results, prompts, compact):
    from .gemma_q32_mother import sealed, signature

    manifest = s.read(results/Q128_ARCHIVE/"verified90.json", Q128_SHA)
    seen = set()
    for batch, workers in manifest["workers"].items():
        dirname = {"confirm84":Q128_ARCHIVE, "six":"gemma-live-q128-close-prefix-v2"}[batch]
        for lane, w in workers.items():
            path = results/dirname/lane/"raw.log"
            s.check(w["end_ok"] and Path(w["raw_path"]).parts[-3:] == path.parts[-3:], "Archive lane")
            for line in sealed(path, w["raw_sha256"]).splitlines():
                if not line.startswith(b"{"):
                    continue
                r = json.loads(line)
                if r.get("kind") != "arm" or r["treatment"] is not False:
                    continue
                i, raw = r["index"], r["raw"]
                c = compact[i]
                prompt_sha, prefill = prompts[i]
                s.check(i not in seen and raw["error"] is None and prompt_sha == c["input_sha256"]
                        and raw["encoder"][0] == prefill and raw["ids"] == c["ids"]
                        and raw["physical_positions"] == c["projections"]
                        and [signature(e) for e in raw["events"]] == c["tape"]
                        and all(raw[k] == c[v] for k,v in (("D","decoder_F"),("F","F"),
                                ("Q","decoder_Q"),("E","encoder_F"),("N","N"),("correct","correct"))),
                        f"Unmatched historical tape at {i}")
                seen.add(i)
                yield raw["events"]
    s.check(seen == set(range(90)), "Incomplete historical Q128 subset")


def report(results):
    root = results/"ordered-mask-right-prefix-1130-v1"
    frozen = s.read(root/"gemma-frozen-p.json", FREEZE)
    ev = s.read(root/"gemma-S-evidence.json", frozen["p_only_evidence_sha256"])
    s.check(frozen["p"] == [1, 4] and frozen["selection_arms"] == ["S"], "Unexpected policy")
    stats = {q: defaultdict(Counter) for q in (32, 64, 128)}
    seen = set()
    prompts, compact128 = {}, {}

    def record(i, q, positions, out):
        s.check((i,q) not in seen and 0 <= i < 90, "Duplicate/unregistered case")
        seen.add((i,q))
        for k, v in account(q, positions, out).items():
            stats[q][k].update(v)
        stats[q]["bills"].update(cases=1, F=out["F"], N=out["N"], correct=int(out["correct"]))

    def q32(i, identity, out, trace):
        record(i, 32, trace["positions"], out)
        prompts[i] = (out["input_sha256"], trace["encoder"][0])
        for k, v in phases(32, trace["steps"]).items():
            stats[32][k].update(v)

    rec = inventory(results, visitor=q32)
    for a in ("gemma", "gemma-r2"):
        for lane in ("A1", "A3"):
            for row, sha in s.lines(root/a/lane/"progress.jsonl"):
                if row["kind"] != "case" or row["p"] != [1,4]:
                    continue
                i, q = row["i"], row["q"]
                s.check(q in (64,128) and row["close"] is False
                        and ev["source_rows"][f"{i}:{q}:1/4"] == sha, "Unsealed source")
                record(i, q, row["projections"], row)
                if q == 128:
                    compact128[i] = row
    for steps in raw128(results, prompts, compact128):
        for k, v in phases(128, steps).items():
            stats[128][k].update(v)
    for q, table in stats.items():
        a = ev["grid"]["1/4"][str(q)]["all90"]
        s.check(all((i,q) in seen for i in range(90)) and table["all"]["selected"] == a["decoder_Q"]
                and all(table["bills"][k] == a[k] for k in ("F","N","correct","cases")), "Seal bills")
    return dict(schema="gemma-S-headroom-v1", scope="unchanged control path; not an OPEN effect",
                frozen_sha=FREEZE, q32_sources=rec["ordered_sources_sha256"],
                q128_source_manifest=Q128_SHA, by_q=stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    print(json.dumps(report(ap.parse_args().results), indent=2, sort_keys=True))
