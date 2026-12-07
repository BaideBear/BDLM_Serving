"""Install in a fresh copy of the sealed headroom FIFO snapshot only."""
from pathlib import Path
import hashlib
import sys

root = Path(sys.argv[1])
p = root/"tools/mixedq_scheduler32.py"
s = p.read_text()
assert hashlib.sha256(s.encode()).hexdigest() == "d8c3d42b87d6dd93dc3bbd328cf975fea08ae128df63ec122e89e2c8ed480d44"
lo = s.index("        key = self.n, rows, flags", s.index("    def lookup(self, rows, flags):"))
hi = s.index("    def request_menu(", lo)
s = s[:lo]+'''        key = self.n, rows
        if key not in self.costs:
            self.costs[key] = fixed_curve.lookup(self.db, self.n, rows)
        return self.costs[key]

'''+s[hi:]
s = s.replace("from experiments.soft_headroom10 import overlay", "from experiments.fixed_batch_interp import curve as fixed_curve\nfrom experiments.soft_headroom10 import overlay", 1)
p.write_text(s)
p = root/"experiments/soft_headroom10/overlay.py"
s = p.read_text()
assert hashlib.sha256(s.encode()).hexdigest() == "dc208c4c5698ca77e329010fcc7feb7671bd1e1baaf2813095fb85710dd210b6"
s = s.replace('    if MODE == "control" or receipt', '''    hr["lookup"] = (receipt.get("predicted_iter") or {}).get("status", "unsupported")
    if MODE == "control" or receipt''')
s = s.replace('    e = error(db, t0["context"], band0, policy.n)', '''    from experiments.fixed_batch_interp.curve import slice_for
    e = slice_for(db, policy.n)[2]''')
p.write_text(s)
