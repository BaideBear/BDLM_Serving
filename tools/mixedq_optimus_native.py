"""Run the pinned Optimus engine's own forward estimator on the target checkpoint."""

from argparse import ArgumentParser
import os
from pathlib import Path
import runpy
import sys


UPSTREAM = "7343a37b2a69337caa452f17b59727dc6665f039"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, required=True)
    parser.add_argument("--chunks", nargs="+", type=int, required=True)
    parser.add_argument("--output-length", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    source = args.source.resolve(strict=True)
    if (source/"upstream.commit").read_text().strip() != UPSTREAM:
        raise ValueError("Optimus source snapshot does not match the experiment pin")
    checkpoint = args.checkpoint.resolve(strict=True)
    out = args.out.resolve()
    run = source/"scheduler/build_fwd_estimator.py"
    out.mkdir()
    (out/"upstream.commit").write_text(UPSTREAM + "\n")
    print("Original Optimus estimator with unmodified M2T-only engine", flush=True)
    os.chdir(source)
    sys.path.insert(0, str(source))
    sys.argv = [str(run), str(checkpoint), "--batch-sizes", *map(str, args.batches),
                "--chunk-sizes", *map(str, args.chunks), "--fixed-input-len", "32",
                "--fixed-output-len", str(args.output_length), "--block-length", "32",
                "--tp", "1", "--num-repeats", str(args.repeats), "--output-dir", str(out)]
    runpy.run_path(str(run), run_name="__main__")


if __name__ == "__main__":
    main()
