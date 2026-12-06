"""Install diagnostic-only timestamps in a private copy (files may be hardlinks)."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
light = "--timeline-only" in sys.argv[2:]


def replace(rel, substitutions):
    p = root / rel
    s = p.read_text()
    for old, new in substitutions:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    tmp = p.with_suffix(".rtprofile.tmp")
    tmp.write_text(s)
    tmp.replace(p)


stamps = [('"initial_ms": initial_ms if i == 0 else 0,',
           '"initial_ms": initial_ms if i == 0 else 0,\n'
           '                        "end_ms": elapsed(fifo_start),' +
           ('' if light else '\n                        "settlement_ms": driver.decoder_settlement_profile,'))]
replace("tools/mixedq_scheduler32.py", stamps + ([] if light else [
    ('driver.decoder_timing = timer\n            driver.audit_private_layout',
     'driver.decoder_timing = timer\n            driver.profile_settlement = True\n            driver.audit_private_layout'),
]))
if "--settlement-only" in sys.argv[2:]:
    replace("tools/mixedq_scheduler32.py", [
        ('"settlement_ms": driver.decoder_settlement_profile,',
         '"settlement_ms": driver.decoder_settlement_profile,\n'
         '                        "compact_events": sum("dirty_before" not in r.state.last_event for r in ready),'),
    ])
if light or "--settlement-only" in sys.argv[2:]:
    sys.exit(0)
replace("bdlm_serving/runtime/mixedq_request_srt.py", [
    ('        self.drain_prompt_check()\n        if selected is not None and observe_ready:',
     '        self.drain_prompt_check()\n        if timing and selected is not None:\n'
     '            timing.mark("prelaunch")\n        if selected is not None and observe_ready:'),
    ('            timing.mark("model_submit")',
     '            timing.mark("model_submit")\n            if selected is not None:\n'
     '                timing.end_event.synchronize()\n                timing.mark("model_wait")'),
    ('        if self.audit_kv:\n            if not torch.stack',
     '        if timing and selected is not None:\n            timing.mark("finite_check")\n'
     '        if self.audit_kv:\n            if not torch.stack'),
])
