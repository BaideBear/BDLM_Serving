"""Register the first-step experiment and estimate work from archived paths. No inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


MANIFEST_HASH = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
RUN = "first-step-90-llada512-gemma1024"
MODELS = {
    "llada21": (32, 512, "llada21-reference90-wave", ("A2", "A3")),
    "gemma": (256, 1024, "gemma-wave-reference90", ("H0", "H4")),
}


def load(path):
    return json.loads(path.read_bytes())


def project(base):
    rt = base / "runtime/t2t-native-1125"
    res = base / "results"
    manifest = (rt / "prefix90/samples.json").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST_HASH:
        raise ValueError("wrong frozen90")
    tasks = json.loads(manifest)["samples"]
    source = load(res / "ordered-mask-right-prefix-1130-v1/llada-small-release90.a5oQMeIR/verified-small-full.json")
    half = {r["index"]: r for r in source["rows"] if r["q"] == 16}
    result = {}
    for model, (b, cap, wave, devices) in MODELS.items():
        ledger = []
        for t in tasks:
            i = t["index"]
            n = load(rt / "frozen90-native" / model / f"{i:02d}-native{b}.json")
            w = load(rt / "prefix90" / wave / f"{i:02d}-flow_w2.json")
            if model == "llada21":
                cutoff = len(n["prompt_ids"]) + cap
                counts = Counter()
                for e in n["events"][1:]:
                    if e["q_start"] < cutoff:
                        counts[e["block"]] += int(e["phase"] == "denoise")
                tn = sum(max(1, count) for count in counts.values())
                tw = sum(e["absolute_positions"][0] < len(w["prompt_ids"]) + cap for e in w["events"][1:])
                h = half[i]
                length, eff, calls = h["score"]["N"], h["score"]["N"], h["score"]["F"]
                resident = None
            else:
                tn = sum(n["decoder_steps_per_canvas"][:cap // b])
                trace = [e for e in w["trace"] if e["head"] < cap // b]
                tw = len(trace)
                resident = sum(e["active"] == 2 and e["head"] + 1 < cap // b for e in trace[1:])
                h = load(res / "gemma-combined-sparse-h0.q128.oWm7WLQl/H0/Q128" / f"{i:02d}.json")
                length, eff, calls = h["output_length"], h["N"], h["decoder_F"]
            for case in (n, w, h):
                if any(case[k] != t[k] for k in ("index", "task_id", "seed")):
                    raise ValueError(f"mismatched case {model}/{i}")
            tr = max(1, calls * min(1, cap / max(1, length)))
            ledger.append(dict(index=i, decisions=[tn, tw, tr],
                               clipped_effective=[min(cap, n["output_tokens"]), min(cap, w["output_tokens"]), min(cap, eff)],
                               resident_w2_proxy=resident))
        total = sum(sum(row["decisions"]) for row in ledger)
        k = total - 3 * len(ledger)
        if model == "llada21":
            seconds = total * .73
        else:
            nr = sum(row["resident_w2_proxy"] for row in ledger)
            seconds = (k - nr) * 8.1176 + nr * 28.355 + total * .3
        result[model] = dict(block=b, max_new_tokens=cap, devices=devices,
                             expected_paths=3 * len(ledger), estimated_decisions=total,
                             estimated_anchors=k, estimated_two_card_hours=seconds / 7200,
                             paths=["native", "flow_w2", "uniform"], per_question=ledger)
    return dict(protocol=RUN, samples_sha256=MANIFEST_HASH, measured=False,
                note="Only mothers run to EOS/cap. Uniform length is a fixed half-block proxy; capped histories are estimates, not new traces.",
                models=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("/data1/project_data/gx-erqw-20261123"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    payload = project(args.base)
    if args.output:
        data = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
        if args.output.exists():
            if args.output.read_bytes() != data:
                raise SystemExit("conflicting registration; refusing to overwrite")
        else:
            with args.output.open("xb") as fh:
                fh.write(data)
    for m, r in payload["models"].items():
        print(m, "cap", r["max_new_tokens"], "estimated nonterminal anchors", round(r["estimated_anchors"]),
              "hours/two cards", round(r["estimated_two_card_hours"], 2))
