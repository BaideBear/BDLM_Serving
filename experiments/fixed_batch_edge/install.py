"""Apply only to the one-dimensional interpolation experiment snapshot."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
p=root/"tools/mixedq_scheduler32.py"
s=p.read_text()
def patch(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
patch("from experiments.fixed_batch_interp import curve as fixed_curve",
      "from experiments.fixed_batch_edge import edge as fixed_curve")
patch('        if best is None and sum(a.rows for a in actions) > row_limit:',
'''        if best is None and not fixed_curve.curve.slice_for(self.db, self.n)[0] and not self.db._blocked:
            actions = fixed_curve.no_clock(menus, row_limit)
            fallback_reason = "missing_batch_gain_only"
        elif best is None and sum(a.rows for a in actions) > row_limit:''')
patch('            retired, new_tokens = 0, 0','            closed_heads = 0\n            retired, new_tokens = 0, 0')
patch('                retired += len(event["retired"])','''                closed_heads += int(bill["block_start"] in event["retired"])
                retired += len(event["retired"])''')
patch('                                   hr=selection.get("hr")))','''                                   closed_heads=closed_heads,
                                   chosen_clock=(selection.get("predicted_iter") or {}).get("status"),
                                   hr=selection.get("hr")))''')
p.write_text(s)
