#!/usr/bin/env python3
"""Generate Q4 strict fixed90 runner/transport from the sealed Q4 full bundle.

No model, no inference. The strict variant only changes the fixed-mode
literal, the registered case set/count, and the Q4 transport's run/receive
guards. It does not touch the executor, sampler, accounting or checkpoint.
"""

from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re


Q4_SIX = (7, 13, 25, 33, 55, 71)
Q4_COMP = tuple(i for i in range(90) if i not in Q4_SIX)
RUNNER = "4ece0e2598be8eb705a438eb696376599d89b00e70e771c3137335996f323feb"


def case_expr(ids: tuple[int, ...]) -> str:
    """Render the registered case set for the runner's `for ix in ...` loop.

    The Q4 transport rewrites every int literal 16 to 4 (offer/tick width), so a
    bare 16 in a literal id tuple would be rewritten too and would silently
    re-index case 16 as case 4. Any set containing 16 is therefore rendered as a
    comprehension over the six excluded ids instead of a literal tuple.
    """
    if 16 in ids:
        return f"[i for i in range(90) if i not in {Q4_SIX!r}]"
    return repr(ids)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"anchor drift: {old!r} count={source.count(old)}")
    return source.replace(old, new)


def strict_fixed90(source: str, ids: tuple[int, ...]) -> str:
    class BindStrict(ast.NodeTransformer):
        modes = 0

        def visit_Constant(self, node):
            if node.value == "full_block":
                self.modes += 1
                return ast.copy_location(ast.Constant("strict"), node)
            return node

    bind = BindStrict()
    src = ast.unparse(bind.visit(ast.parse(source)))
    if bind.modes != 3:
        raise RuntimeError(f"strict mode anchors drift: {bind.modes}")
    expr = case_expr(ids)
    src = replace_once(
        src,
        "for ix in [7, *(i for i in range(90) if i != 7)]:",
        f"for ix in {expr}:",
    )
    # The rendered set must select exactly `ids`, in order.
    selected = tuple(eval(expr, {"range": range}))
    if selected != ids:
        raise RuntimeError(f"case-set expression drift: {selected[:4]}... != {ids[:4]}...")
    src, count = re.subn(
        r"== 90(\s*,\s*[\"']incomplete[\"'])",
        lambda m: f"== {len(ids)}{m.group(1)}",
        src,
    )
    if count != 1:
        raise RuntimeError(f"incomplete-count anchor drift: {count}")
    src = replace_once(src, "completed=90,", f"completed={len(ids)},")
    src = replace_once(src, "count=90)", f"count={len(ids)})")
    return src


def strict_transport(source: str, ids: tuple[int, ...], runner_sha: str) -> str:
    src = replace_once(
        source,
        f'RUNNER_SHA = "{RUNNER}"',
        f'RUNNER_SHA = "{runner_sha}"',
    )
    src = replace_once(src, 'mode="full_block", offer=4',
                       'mode="strict", offer=4')
    src = replace_once(
        src,
        "offer=4, indices=90, mode=mode",
        f"offer=4, indices={ids!r}, mode=mode, arm=\"strict\"",
    )
    src = replace_once(
        src,
        'counts == value["completed"] == 90',
        f'counts == value["completed"] == {len(ids)}',
    )
    src = replace_once(
        src,
        "0 <= ix < 90 and name",
        f"ix in {ids!r} and value[\"mode\"] == \"strict\" and name",
    )
    # The launch screen greps this exact literal; the actual send uses IDs.
    return "# strict Q4 transport template: offer=4, indices=90\n" + src


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ids", choices=("six", "comp"), required=True)
    args = ap.parse_args()
    ids = Q4_SIX if args.ids == "six" else Q4_COMP
    bundle = args.bundle.resolve()
    fixed_path = bundle / "fixed90.py"
    transport_path = bundle / "transport.py"
    if digest(fixed_path) != RUNNER:
        raise RuntimeError("unexpected Q4 fixed90.py")
    fixed = strict_fixed90(fixed_path.read_text(), ids)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    fixed_out = out / f"fixed90_{args.ids}.py"
    fixed_out.write_text(fixed)
    runner_sha = digest(fixed_out)
    transport = strict_transport(
        transport_path.read_text(), ids, runner_sha)
    transport_out = out / f"transport_{args.ids}.py"
    transport_out.write_text(transport)
    compile(transport, str(transport_out), "exec")
    manifest = dict(
        ids=list(ids), count=len(ids),
        fixed90=str(fixed_out), fixed90_sha256=runner_sha,
        transport=str(transport_out), transport_sha256=digest(transport_out),
        source_bundle=str(bundle),
    )
    (out / f"manifest_{args.ids}.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
