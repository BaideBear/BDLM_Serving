"""Export only counts, response summaries and numeric traces from a sealed archive."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from tools.response90_empirical import REPORTS, SEALED, decisions
from tools.response90_summary import BASE, CAPS
from tools.response90_support import band, cell


MASK_LABELS = ("0", "(0,1/8]", "(1/8,1/4]", "(1/4,1/2]",
               "(1/2,3/4]", "(3/4,1)", "1")


def mask_band(n, width):
    if not n:
        return 0
    for i, cut in enumerate((1, 2, 4, 6), start=1):
        if 8 * n <= cut * width:
            return i
    return 5 if n < width else 6


def increase(bills, low, high):
    delta = bills[high]["m2t"] - bills[low]["m2t"]
    return delta, "more" if delta > 0 else "less" if delta < 0 else "same"


def averaged(cases, field):
    return sum(c[field] / c["states"] for c in cases.values()) / len(cases)


def response_rows(responses):
    result = []
    for (m, cold, q), cases in sorted(responses.items()):
        totals = sum((c["states"] for c in cases.values()))
        result.append(dict(m=m, cold=cold, q=q, anchors=totals, questions=len(cases),
                           m2t_mean=averaged(cases, "m2t"), gain=averaged(cases, "gain"),
                           more=sum(c["more"] for c in cases.values()),
                           less=sum(c["less"] for c in cases.values()),
                           same=sum(c["same"] for c in cases.values())))
    return result


def summarize(model, root, index, trace_index):
    width = BASE[model][-1]
    report = index.with_suffix(".json").read_bytes()
    if sha256(report).hexdigest() != REPORTS[model]:
        raise ValueError("unexpected sealed accounting report")
    reference = json.loads(report)["models"][model]
    geom = defaultdict(Counter)
    density = defaultdict(Counter)
    tail = defaultdict(Counter)
    responses = defaultdict(lambda: defaultdict(Counter))
    arms = defaultdict(Counter)
    decoded = defaultdict(Counter)
    traces = defaultdict(list)
    modes = Counter()
    for i, _, path, mode, _, header, row, _, bills, frame in decisions(
            model, root, index, with_head_frame=True):
        state = row["state"]
        head = state["head"] if isinstance(state["head"], dict) else state
        m, u, d = (head[k] for k in ("M", "U", "D"))
        m_group, u_group, d_group = mask_band(m, width), band(u, width), band(d, width)
        for view, y in (("MU", u_group), ("MD", d_group)):
            density[view, path, m_group, y][i] += 1
            density[view, "all", m_group, y][i] += 1
        geom[cell(model, row, header.get("prompt_rows"), CAPS[model])][path] += 1
        modes[path, mode] += 1
        prev = None
        values = []
        for q, bill in sorted(bills.items()):
            m2t = bill["m2t"]
            values.append(m2t)
            arms[path][q] += 1
            decoded[path][q] += m2t
            if q <= width:
                stats = responses[m_group, bool(u), q][i]
                stats["states"] += 1
                stats["m2t"] += m2t
                if prev is not None:
                    gain, sign = increase(bills, prev, q)
                    stats["gain"] += gain
                    stats[sign] += 1
            prev = q
        if 2 * width in bills:
            _, sign = increase(bills, width, 2 * width)
            for sub in (path, "all"):
                t = tail[sub, mode]
                t["anchors"] += 1
                t[sign] += 1
                for q, label in ((width, "B"), (2 * width, "2B")):
                    for k in ("decoder_q", "m2t", "dN"):
                        t[f"{label}_{k}"] += bills[q][k]
        if i == trace_index:
            traces[path].append(dict(block=frame[0], M=m, U=u, D=d, mode=mode, m2t=values))
    for path, cohorts in reference["paths"].items():
        reference_arms = cohorts["full90"]["by_q"]
        expected = {int(q): a["arms"] for q, a in reference_arms.items()}
        expected_decoded = {int(q): a["metrics"]["m2t"]["total"] for q, a in reference_arms.items()}
        if arms[path] != expected or decoded[path] != expected_decoded:
            raise ValueError(f"budget counts differ from sealed {model}/{path} report")
    pattern = Counter(tuple(sorted(paths)) for paths in geom.values())
    new_pattern = Counter(tuple(sorted(paths)) for k, paths in geom.items()
                          if k[0] in ("can_open", "resident"))
    if (len(geom) != reference["three_path_state_support"]["full90"]["all"]["observed_cells"]
            or sum(new_pattern.values()) !=
            reference["three_path_state_support"]["full90"]["eligible_2b"]["observed_cells"]):
        raise ValueError("coverage differs from sealed report")
    for path, records in traces.items():
        if any(b["block"] < a["block"] for a, b in zip(records, records[1:])):
            raise ValueError(f"non-monotone traced physical blocks: {path}")
    if set(traces) != set(arms):
        raise ValueError("trace question missing one or more mother paths")
    return dict(model=model, metric="m2t_per_decision", width=width, budgets=(*BASE[model], width * 2),
                index_sha256=SEALED[model], report_sha256=REPORTS[model], trace_index=trace_index,
                mask_labels=MASK_LABELS, traces=traces, response=response_rows(responses),
                density=[dict(view=v, path=p, m=m, y=y, anchors=sum(c.values()), questions=len(c))
                         for (v, p, m, y), c in sorted(density.items())],
                modes=[dict(path=p, mode=m, anchors=n) for (p, m), n in sorted(modes.items())],
                source_overlap=[dict(paths=p, cells=pattern[p], eligible_2b=new_pattern[p])
                                for p in sorted(pattern)],
                joint=[dict(path=p, mode=m, **counts) for (p, m), counts in sorted(tail.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SEALED)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("--trace-index", type=int, default=0)
    args = parser.parse_args()
    data = summarize(args.model, args.root, args.index, args.trace_index)
    print(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
