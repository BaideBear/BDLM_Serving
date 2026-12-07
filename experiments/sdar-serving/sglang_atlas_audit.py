"""Read-only provenance and probe-head audit for SGLang atlas shards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def audit(directories):
    accepted = {}
    fingerprint = None
    for directory in directories:
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["schema"] != "sdar-sglang-atlas-qualification-v1":
            raise ValueError(f"{directory}: incompatible schema")
        current = manifest["inputs"]["ordered_ids_sha256"]
        if fingerprint is not None and fingerprint != current:
            raise ValueError(f"{directory}: different frozen request registry")
        fingerprint = current
        for index, path in manifest["completed_trajectories"]:
            key = (index, path)
            if key in accepted:
                raise ValueError(f"duplicate complete trajectory: {key}")
            records = [json.loads(line) for line in
                       (directory / f"{index:03d}-{path}.jsonl").open()]
            if not records or records[-1].get("kind") != "summary" \
                    or records[-1].get("status") != "complete":
                raise ValueError(f"{key}: no complete summary")
            for record in records[:-1]:
                if record["kind"] not in (
                    "decision", "bootstrap_mother",
                    "native_mother_after_frozen_free_retire",
                ):
                    raise ValueError(f"{key}: unknown step type")
                source = record.get("normalized_probe_state")
                scan = record["scan"]
                if source is None:
                    source = record["state"]
                    if scan and path == "native" and not any(
                        source[name] for name in ("M", "U", "D")
                    ):
                        raise ValueError(f"{key}: old clean head may need free retirement")
                if scan and [arm["offer"] for arm in scan] != source["menu"]:
                    raise ValueError(f"{key}: probe menu belongs to a different head")
                for arm in scan:
                    head = source["head"]
                    if arm["head_before"] != head or arm.get("probe_target_head", head) != head:
                        raise ValueError(f"{key}: probe head changed after state measurement")
                    upper = head + (64 if arm["offer"] == 64 else 32)
                    if not all(head <= row < upper for row in arm["rows"]):
                        raise ValueError(f"{key}: query rows outside the probe head/tail")
                    if arm["M2T"] != len(arm["updates"]) or not all(
                        row in arm["rows"] for row, _, _ in arm["updates"]
                    ):
                        raise ValueError(f"{key}: M2T does not belong to paid rows")
                    by_block = {
                        str(block): sum(row // 32 == block
                                        for row, _, _ in arm["updates"])
                        for block in sorted({row // 32 for row, _, _ in arm["updates"]})
                    }
                    if "m2t_by_block" in arm and arm["m2t_by_block"] != by_block:
                        raise ValueError(f"{key}: M2T block attribution changed")
            accepted[key] = dict(
                file=str(directory / f"{index:03d}-{path}.jsonl"),
                code_sha256=manifest["code_sha256"],
                normalized=any("normalized_probe_state" in r for r in records[:-1]),
                steps=len(records) - 1,
            )
    return dict(
        schema="sdar-sglang-atlas-audit-v1",
        input_sha256=fingerprint,
        trajectories=len(accepted),
        indices=sorted({index for index, _ in accepted}),
        paths=sorted({path for _, path in accepted}),
        legacy_attribution=sum(not value["normalized"] for value in accepted.values()),
        entries=[dict(index=i, path=p, **accepted[i, p]) for i, p in sorted(accepted)],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(audit(args.shards), sort_keys=True))


if __name__ == "__main__":
    main()
