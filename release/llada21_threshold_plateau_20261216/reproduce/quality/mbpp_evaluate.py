"""Run EvalPlus checks without copying the full oracle into worker processes."""

import argparse
import json
from pathlib import Path
import pickle
import sys

from evalplus.data import get_mbpp_plus, get_mbpp_plus_hash, load_solutions
from evalplus.evaluate import check_correctness


def shard(cache, destination):
    """Split the locally built, trusted EvalPlus oracle by task."""
    with cache.open("rb") as stream:
        oracle = pickle.load(stream)
    for task_id, results in oracle.items():
        key = task_id.split("/")[1]
        with (destination / (key + ".pkl")).open("xb") as stream:
            pickle.dump(results, stream)


def evaluate(samples, oracle_dir):
    problems = get_mbpp_plus()
    supplied = {}
    for sample in load_solutions(str(samples)):
        task_id = sample["task_id"]
        assert task_id in problems and task_id not in supplied
        supplied[task_id] = sample["solution"]
    assert supplied.keys() == problems.keys()

    scores = {}
    for index, task_id in enumerate(supplied, 1):
        key = task_id.split("/")[1]
        with (oracle_dir / (key + ".pkl")).open("rb") as stream:
            expected = pickle.load(stream)
        result = check_correctness(
            "mbpp", 0, problems[task_id], supplied[task_id], expected, fast_check=True
        )
        scores[task_id] = [{"base_status": result["base"][0], "plus_status": result["plus"][0]}]
        del expected
        if index % 50 == 0:
            print(f"EvalPlus checked {index}/{len(problems)}", file=sys.stderr, flush=True)
    json.dump({"hash": get_mbpp_plus_hash(), "eval": scores}, sys.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    split = subparsers.add_parser("shard")
    split.add_argument("cache", type=Path)
    split.add_argument("destination", type=Path)
    run = subparsers.add_parser("evaluate")
    run.add_argument("samples", type=Path)
    run.add_argument("oracle_dir", type=Path)
    args = parser.parse_args()
    if args.mode == "shard":
        shard(args.cache, args.destination)
    else:
        evaluate(args.samples, args.oracle_dir)


if __name__ == "__main__":
    main()
