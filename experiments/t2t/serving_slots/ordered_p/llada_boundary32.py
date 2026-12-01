"""CPU replay of boundary-only D on the sealed A1 .85/.50 Q=B=32 S tape."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from experiments.t2t.serving_slots.ordered_p.llada_open32 import B, Law
from experiments.t2t.serving_slots.ordered_p.llada_v5_b32 import (
    CAP, ROOT, RequestB, digest, require,
)
from experiments.t2t.serving_slots.ordered_p.llada_v5_b32_seal import MASK, audit

EOS = 156892
SEAL = "bfa2bd0138b404d17ba4d9be8400c7ba26c97c166ac772a36adda6c745ebc657"
PHYSICAL = ("F", "q", "visible_kv", "layer_physical_q", "expert_extra_calls",
            "layer_kv_writes", "lm_head_q")


class Tape:
    """Consume committed edits only; never reconstruct logits or draw tokens."""
    def __init__(self, trace):
        self.trace = trace
        self.index = -1

    def project(self, rows, inputs, keys, end):
        self.call = (rows, tuple(inputs), keys, end)
        self.sample_call = None
        self.index += 1
        if not self.index:
            require(rows == tuple(range(end)) and keys == set(rows), "Prefill drift")
            return dict(F=1, q=len(rows), visible_kv=end), None
        e = self.trace[self.index-1]
        require(e["rows"] == list(rows) and e["q"] == e["lm_head_q"] == len(rows)
                and e["layer_physical_q"] == e["layer_kv_writes"] == [len(rows)]*20
                and e["F"] == 1 and e["expert_extra_calls"] == 0
                and e["visible_kv"] == end and keys == set(range(end))-set(e["masked_kv"]),
                f"Projection differs from physical receipt at F={self.index}")
        return {k: e[k] for k in PHYSICAL}, self.index

    def sample(self, current, rows, sampled, old_ids, mask):
        require(current == self.index and self.sample_call is None and mask == MASK,
                "Sampler consumed a stale or duplicate call")
        self.sample_call = (rows, sampled, tuple(old_ids), mask)
        e = self.trace[self.index-1]
        old = dict(zip(sampled, old_ids, strict=True))
        require(list(sampled) == e["sampled"] and all(old[p] == a and a != b
                for p, a, b in e["updates"]), "Sampler inputs/committed edit drift")
        return {p: b for p, _, b in e["updates"]}


def canonical_event(e):
    out = dict(e, updates=[list(u) for u in e["updates"]])
    if out["phase"] == "open32":
        require(out.pop("open")["kind"] == "boundary", "Tail OPEN is not D")
        out["phase"] = "ordinary"
    return out


def replay(stock, prompt, cap=CAP):
    require(stock["failure"] is None and not stock["opened"], "Expected successful S")
    trace = stock["trace"]
    s, d = (RequestB(Tape(trace), prompt, cap=cap, arm="S", law=Law(1, 8),
                     mask_id=MASK, eos_ids=[EOS]) for _ in range(2))
    # RequestB's S/L restriction is an experiment registration; after the
    # common prefill, the inherited controller implements D without overrides.
    require(s.backend.call == d.backend.call and not d.records and d.pending is None,
            "D must not intervene in prefill")
    d.arm = "D"
    opened = set()
    grants = []
    ragged = 0
    eligible = False
    for i, e in enumerate(trace, 1):
        start = s.head
        require(not s.done and not d.done and (d.pending is not None) == eligible,
                f"Unexpected pending grant at F={i}")
        if eligible:
            span = list(range(start, start+B))
            t = d.pending
            require((t.kind, t.block_start, t.parent_start, t.parent_version, t.after_F)
                    == ("boundary", start, start-B, d.version, i-1), "Invalid grant scope")
            require(start not in opened and not s.initialized.intersection(span)
                    and not s.dirty and s.ids[start:start+B] == [MASK]*B
                    and e["phase"] == "ordinary" and e["head_dense"]
                    and e["rows"] == e["head_rows"] == e["sampled"] == e["cold"] == span
                    and not e["prefix"] and not e["tail_rows"], "Not a cold full ordinary first call")
            opened.add(start)
            grants.append((i, start))
        a, b = s.step(), d.step()
        require((b["phase"] == "open32") == eligible and a["phase"] == "ordinary"
                and canonical_event(a) == canonical_event(b) == e, f"Trace drift at F={i}")
        require(s.backend.call == d.backend.call and s.backend.sample_call == d.backend.sample_call
                and bool(e["sampled"]) == (d.backend.sample_call is not None),
                f"Project/sample arguments differ at F={i}")
        for key in ("head", "ids", "tokens", "dirty", "initialized", "stall", "version",
                    "done", "failed", "promoted", "discarded"):
            require(getattr(s, key) == getattr(d, key), f"{key} drift at F={i}")
        require(not s.opened and d.opened == opened and all(p <= d.head for p in opened)
                and not b["tail_rows"], "Boundary grant leaked to a successor")
        eligible = False
        if a["retired"] and not s.done:
            require(a["retired"] == [start] and s.head == start+B and not s.eos_in(start)
                    and s.head < s.end, "Invalid nonterminal retirement")
            eligible = s.head+B <= s.end
            ragged += not eligible
        if s.done:
            require(a["retired"] == [start] and (s.eos_in(start) or start+B >= s.end)
                    and d.pending is None, "Incorrect terminal retirement")
    require(s.done and d.done and s.backend.index == d.backend.index == len(trace),
            "Truncated or extra decoder steps")
    sr, dr = s.report(), d.report()
    # Use the actual report partitions, not just the boundary count times B.
    for k in ("output_ids", "F", "Q", "prefill_F", "prefill_Q", "rebuild_F", "rebuild_Q",
              "max_decoder_Q", "tail_Q", "discarded_tail_Q"):
        require(stock[k] == sr[k] == dr[k], f"Output or total bill drift: {k}")
    require({str(k): v for k, v in dr["retirement_F"].items()} == stock["retirement_F"]
            and dr["early_OPEN_F"] == dr["ordinary_tail_Q"] == 0 and not dr["promoted"]
            and not dr["discarded"] and dr["OPEN_F"] == dr["boundary_OPEN_F"] == len(grants)
            and dr["OPEN_Q"] == B*len(grants) and sr["OPEN_F"] == sr["OPEN_Q"] == 0
            and sr["ordinary_F"] == stock["ordinary_F"] == dr["ordinary_F"]+dr["OPEN_F"]
            and sr["ordinary_Q"] == stock["ordinary_Q"] == dr["ordinary_Q"]+dr["OPEN_Q"],
            "Incorrect retirement or ordinary/OPEN partition")
    ids = dr["output_ids"]
    require(ids and MASK not in ids and EOS not in ids[:-1] and (ids[-1] == EOS or len(ids) == cap)
            and len(ids)-ids.count(EOS) == stock["N"], "Frozen cohort delivery/count drift")
    return grants, ragged


def verify(root, references):
    raw = (root/"formal-v5-b32-frozen90.json").read_bytes()
    require(sha256(raw).hexdigest() == SEAL, "Not the sealed A1 v5 Q32 S/L run")
    sealed = json.loads(raw)
    require(audit(root, ROOT) == sealed, "Archive, exit, source or formal seal changed")
    count, witness, case_proofs = Counter(), Counter(), []
    with (root/"run.log").open("rb") as stream:
        for line in stream:
            if not line.startswith(b"{"):
                continue
            case = json.loads(line)
            if case.get("kind") != "case":
                continue
            i = case["index"]
            ref = json.loads((references/f"{i:02d}-native32.json").read_bytes())
            prompt = ref["prompt_ids"]
            require(i == len(case_proofs) and all(ref[k] == case[k]
                    for k in ("index", "task_id", "dataset", "seed")) and ref["generation_cap"] == CAP
                    and digest(prompt) == case["input_sha256"] and len(prompt) == case["origin"],
                    f"Frozen prompt/task mismatch at #{i}")
            s, l = (case["arms"][a] for a in ("S", "L"))
            grants, ragged = replay(s, prompt)
            count.update(dict(requests=1, exposed=bool(grants), boundary_F=len(grants),
                              boundary_Q=B*len(grants), ragged_post_retirement=ragged,
                              eos=s["output_ids"][-1] == EOS, cap_without_eos=s["output_ids"][-1] != EOS,
                              **{k: s[k] for k in ("F", "Q", "N", "correct", "prefill_F", "prefill_Q")}))
            # On common prefixes L really executed the boundary dispatch on A1.
            common, prefix_f = [], 0
            for j, e in enumerate(l["trace"]):
                if e.get("open", {}).get("kind") == "tail":
                    break
                require(canonical_event(e) == s["trace"][j], "Physical pre-tail witness diverged")
                prefix_f = j+1
                if e["phase"] == "open32":
                    common.append((j+1, e["head_start"]))
            else:
                require(all(l[k] == s[k] for k in ("output_ids", "rng", "F", "Q", "N", "correct"))
                        and common == grants, "Full no-tail GPU witness diverged")
                witness["whole_requests_with_boundary"] += bool(common)
            require(common == [g for g in grants if g[0] <= prefix_f], "Pre-tail boundary drift")
            witness.update(dict(requests_with_common_boundary=bool(common), common_boundary_F=len(common)))
            case_proofs.append([i, case["case_sha256"], grants, digest(s["output_ids"]),
                                s["rng"], s["N"], s["F"], s["Q"]])
    totals = sealed["cohorts"]["all90"]["S"]
    require(count["requests"] == 90 and all(count[k] == totals[k]
            for k in ("F", "Q", "N", "correct", "prefill_Q")), "Incomplete replay")
    return dict(protocol=sealed["protocol"], arm="D (boundary only)", evidence="CPU replay of sealed S",
                new_gpu_requests=0, source_seal_sha256=SEAL, archive_sha256=sealed["archive_sha256"],
                case_proof_sha256=digest(case_proofs), stock_replay=dict(count),
                added_F=0, added_decoder_Q=0, macro_TPF_reused=totals["macro_TPF"],
                pooled_TE_reused=totals["pooled_TE"], A1_S_L_before_any_tail=dict(witness))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("references", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.references), indent=2, sort_keys=True))
