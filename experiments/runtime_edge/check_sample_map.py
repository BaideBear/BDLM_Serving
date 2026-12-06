"""Validate the GPU witness, then optionally report same-device timing pairs."""
import argparse
import json
from pathlib import Path

from compare_joint import read


def check(root, timings=False):
    anchor = read(root / "rtedge-f3-fast-witness-n256-h0")
    diag = root / "rowmap-c1-witness-h0"
    witness = read(diag)
    keys = ("rounds_digest", "queue_sha256", "actual_Q", "M2T", "committed",
            "decoder_F", "stop_reasons")

    def verify(r):
        for key in keys:
            if r[key] != anchor[key]:
                raise ValueError(f"{r['lane']} disagrees on {key}")

    verify(witness)
    assert witness["path_digest"] == anchor["path_digest"] and witness["path_digest"]
    post = (diag / "b256/256.log").read_text().split("fixed-request warmup done:")[1]
    maps = [tuple(map(int, line.split()[1:])) for line in post.splitlines()
            if line.startswith("MIXEDQ_SAMPLE_MAP ")]
    waves = [json.loads(line) for line in
             (diag / "b256/n256/1-tuned_decoder_moe/rounds.jsonl").read_text().splitlines()]
    assert [q for q, _ in maps] == [w["actual_Q"] for w in waves]
    assert all(0 <= s <= q for q, s in maps)
    pairs = []
    if timings:
        for gpu in (0, 4):
            for i in (1, 2):
                rates = {}
                for mode in ("off", "on"):
                    r = read(root / f"rowmap-c1-r{i}-{mode}-h{gpu}")
                    verify(r)
                    rates[mode] = r["committed_tps"]
                pairs.append(dict(gpu=gpu, pair=i, **rates, pct=100*(rates["on"]/rates["off"]-1)))
    return dict(reference=anchor["lane"], witness=witness, verified_waves=len(maps),
                sampled_rows=sum(s for _, s in maps), pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--timings", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.timings), indent=2))
