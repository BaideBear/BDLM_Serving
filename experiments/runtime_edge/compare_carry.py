"""Check measured token-cache hits, trajectory hashes and uninstrumented paired throughput."""
import json
import sys
from pathlib import Path

from compare_joint import read


def summarize(root):
    anchor = "rtedge-f3-fast-witness-n256-h0"
    diag = "carry-c1-hits-witness-h4"
    rows = [read(root / name) for name in (anchor, "carry-c1-witness-h0", diag)]
    paired = []
    for gpu in (0, 4):
        for repeat in ("", "rep-"):
            pair = [read(root / f"carry-c1-{repeat}{arm}-h{gpu}") for arm in ("control", "time")]
            rows.extend(pair)
            a, b = (r["committed_tps"] for r in pair)
            paired.append(dict(gpu=gpu, repeat=int(bool(repeat)), control=a, candidate=b,
                               pct_change=100*(b/a-1)))
    for k in ("queue_sha256", "rounds_digest", "actual_Q", "M2T", "committed", "decoder_F", "stop_reasons"):
        assert all(r[k] == rows[0][k] for r in rows), k
    assert rows[0]["path_digest"] and all(r["path_digest"] == rows[0]["path_digest"] for r in rows[:3])
    logfile = (root / diag / "b256/256.log").read_text()
    postwarm = logfile.split("fixed-request warmup done:")
    assert len(postwarm) == 2
    hits = [tuple(map(int, line.split()[1:])) for line in postwarm[1].splitlines()
            if line.startswith("MIXEDQ_CARRY ")]
    waves = (root / diag / "b256/n256/1-tuned_decoder_moe/rounds.jsonl").read_text().splitlines()
    assert [q for h, q in hits] == [json.loads(w)["actual_Q"] for w in waves]
    assert all(0 <= h <= q for h, q in hits)
    return dict(rounds=len(hits), hits=sum(h for h, q in hits), total=sum(q for h, q in hits),
                paired=paired, receipts=rows)


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
