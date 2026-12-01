"""Run the remaining shard cases with the unchanged runner and preflight.

The runner hash and the preflight stack stay identical.  Only the third
shard() call (the run loop) sees the remaining indices; the stack and start
receipts still see the full registered shard.
"""

from __future__ import annotations

import sys

from . import llada_clean_open_run as runner


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = None
    for i, arg in enumerate(argv):
        if arg == "--rest":
            rest = argv[i + 1]
            del argv[i:i + 2]
            break
        if arg.startswith("--rest="):
            rest = arg.split("=", 1)[1]
            del argv[i]
            break
    if not rest:
        raise SystemExit("--rest is required")
    rest = tuple(sorted({int(x) for x in rest.split(",") if x}))
    full = runner.shard
    calls = {"n": 0}

    def shard(lane):
        calls["n"] += 1
        return full(lane) if calls["n"] <= 2 else rest

    runner.shard = shard
    return runner.main(argv)


if __name__ == "__main__":
    sys.exit(main())
