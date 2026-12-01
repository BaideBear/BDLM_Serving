"""Export an audited full-width, gradual KV initialization path per model."""
import argparse
from itertools import groupby
import json
from pathlib import Path

from tools.response90_empirical import SEALED, decisions
from tools.response90_summary import BASE


def cold_prefix(states, width):
    first = states[0]
    if (first["M"], first["U"], first["D"]) != (width, width, 0):
        return ()
    for i, (a, b) in enumerate(zip(states, states[1:]), start=1):
        arrival = b["arrival"]
        if (b["decision"] != a["decision"] + 1 or b["U"] > a["U"]
                or not 0 < arrival["Q"] <= arrival["q"] * arrival["decoder_f"]
                or a["U"] - b["U"] > arrival["Q"]):
            return ()
        if b["U"] == 0:
            return states[:i + 1]
    return ()


def summarize(model, root, index):
    width = BASE[model][-1]
    best, best_rank = None, None
    for (question, block), records in groupby(
            (x for x in decisions(model, root, index, with_head_frame=True) if x[2] == "uniform"),
            key=lambda x: (x[0], x[-1][0])):
        states = []
        for _, _, _, mode, _, _, row, _, bills, _ in records:
            if model == "gemma":
                head, mother = row["state"]["head"], row["mother_bill"]
                arrival = dict(q=row["mother_offer"], Q=mother["decoder_q"],
                               decoder_f=mother["decoder_f"], m2t=mother["m2t"])
                step = row["index"]
            else:
                head, mother = row["state"]["head"], row["mother"]
                arrival = dict(q=row["offer"], Q=mother["Q"], decoder_f=mother["F"], m2t=mother["m2t"])
                step = row["decision"]
            states.append(dict(decision=step, **{k: head[k] for k in ("M", "U", "D")},
                               mode=mode, arrival=arrival,
                               arms=[dict(q=q, Q=v["decoder_q"], m2t=v["m2t"])
                                     for q, v in sorted(bills.items())]))
        take = cold_prefix(states, width)
        if not take:
            continue
        drops = sum(a["U"] > b["U"] for a, b in zip(take, take[1:]))
        rank = (-drops, len(take), question, block)
        if drops >= 2 and (best_rank is None or rank < best_rank):
            best_rank = rank
            best = dict(question=question, block=block, drops=drops, states=take)
    if best is None:
        raise ValueError(f"no gradual KV initialization in {model} uniform archive")
    return dict(model=model, width=width, path="uniform", schema="partial-kv-trace-v1",
                index_sha256=SEALED[model], **best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SEALED)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    data = summarize(args.model, args.root, args.index)
    print(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
