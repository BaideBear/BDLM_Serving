"""Enable the optional four-threshold ShareGPT sweep on an isolated final runtime."""
from pathlib import Path
import sys

root = Path(sys.argv[1])


def replace(file, old, new):
    path = root / file
    if root.resolve() not in path.resolve().parents:
        raise ValueError(f"refusing to edit a file outside the staged runtime: {path}")
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"{path} does not contain the expected source")
    path.write_text(source.replace(old, new))


runtime = "bdlm_serving/runtime/mixedq_llada_v1.py"
replace(runtime, '_MASK_THRESHOLD = unpack("=f", pack("=f", .85))[0]', '''
MASK_THRESHOLD = float(environ.get("LLADA_MIXEDQ_MASK_THRESHOLD", ".85"))
if MASK_THRESHOLD not in (.70, .75, .80, .85, .90, .95):
    raise ValueError("expected a registered LLaDA 2.1 M2T threshold")
_MASK_THRESHOLD = unpack("=f", pack("=f", MASK_THRESHOLD))[0]'''.lstrip())
replace(runtime, "return select_edits(sampled, old_ids, token.T, conf.T, mask_id)",
        "return select_edits(sampled, old_ids, token.T, conf.T, mask_id, mask_threshold=MASK_THRESHOLD)")
reference = "experiments/t2t/serving_slots/ordered_p/llada_fixed_request.py"
replace(reference, "def select_edits(sampled, old_ids, draft, confidence, mask_id):",
        "def select_edits(sampled, old_ids, draft, confidence, mask_id, *, mask_threshold=.85):")
replace(reference, "natural = masked & (confidence > .85)",
        "natural = masked & (confidence > mask_threshold)")
entry = "release/quality_recovery_20261211/llada.py"
replace(entry, "    scheduler.main()\n", '''    from bdlm_serving.runtime.mixedq_llada_v1 import MASK_THRESHOLD

    scheduler.main()
    (args.output / "decode-policy.json").write_text(json.dumps({
        "mask_threshold": MASK_THRESHOLD, "edit_threshold": .50,
        "head_mask_gate": args.head_mask_gate, "fixed_arm": args.fixed_arm,
    }, sort_keys=True))
''')
