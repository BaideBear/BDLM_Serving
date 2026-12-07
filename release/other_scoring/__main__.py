"""Only download, freeze, verify and prepare. There is deliberately no run/score command."""

import argparse
import json
from pathlib import Path

from .adapters import TASKS, build_manifest, load_manifest, prepare_bundle
from .sources import VerifiedSources, fetch_sources, write_new


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="explicit download into a new directory")
    fetch.add_argument("--destination", type=Path, required=True)
    verify_sources = commands.add_parser("verify-sources")
    verify_sources.add_argument("--source-dir", type=Path, required=True)
    freeze = commands.add_parser("freeze", help="freeze one complete independent workload")
    freeze.add_argument("--task", choices=TASKS, required=True)
    freeze.add_argument("--source-dir", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    for name in ("verify", "prepare"):
        child = commands.add_parser(name)
        child.add_argument("--source-dir", type=Path, required=True)
        child.add_argument("--manifest", type=Path, required=True)
        child.add_argument("--sha256")
        if name == "prepare":
            child.add_argument("--outputs", type=Path, required=True)
            child.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        result = fetch_sources(args.destination)
    elif args.command == "verify-sources":
        result = VerifiedSources(args.source_dir).verify()
    elif args.command == "freeze":
        manifest = build_manifest(args.task, args.source_dir)
        result = {"task": args.task, "count": manifest["count"],
                  "manifest_sha256": write_new(args.output, manifest),
                  "samples_sha256": manifest["samples_sha256"]}
    elif args.command == "verify":
        manifest = load_manifest(args.manifest, args.source_dir, args.sha256)
        result = {"task": manifest["task"], "count": manifest["count"], "verified": True}
    else:
        result = prepare_bundle(args.manifest, args.source_dir, args.outputs,
                                args.destination, args.sha256)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
