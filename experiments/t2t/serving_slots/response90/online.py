"""Every-decision Q response collection. No model generation is emulated here.

Backend owns physical batching, COW/snapshot and RNG mechanics. `step_many`
receives (lane, offer) pairs and returns per-lane bills after all compulsory
subcalls, including commits and generation-time encoder calls, have settled.
It must not implement the mother by advancing a candidate.
"""
import hashlib
import json
import sqlite3
from contextlib import ExitStack
from time import perf_counter


PATHS = ("native", "flow_w2", "uniform")
BLOCK = {"llada21": 32, "gemma": 256}
VERSION = "response90-online-v1"
COUNTERS = ("decoder_f", "encoder_f", "decoder_q", "encoder_q", "m2t", "t2t")


def canonical(x):
    return json.dumps(x, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def random_offer(block, seed, step):
    # Separate keyed counter stream, exactly uniform over four choices (no
    # modulo bias). Resume or alternate branch order cannot consume mother RNG.
    key = canonical([VERSION, "uniform", seed, step]).encode()
    return (block // 8) << (hashlib.sha256(key).digest()[0] & 3)


def legal_offers(state, b):
    if state["terminal"]:
        return ()
    if not state["settled"]:
        raise ValueError("cannot fork inside a transaction")
    for i, s in enumerate([state["head"], state["tail"]]):
        if i and s is None:
            continue
        if not (0 < s["valid"] <= b and 0 <= s["M"] <= s["valid"] and
                0 <= s["U"] <= s["valid"] and 0 <= s["D"] <= s["valid"] - s["U"]):
            raise ValueError("invalid block rows")
    offers = tuple(b // d for d in (8, 4, 2, 1))
    gate = state["open_legal"]
    if not (gate is None or type(gate) is bool) or type(state["tail_usable"]) is not bool:
        raise ValueError("gate must be true/false or explicitly unknown")
    if state["tail_usable"] and state["tail"] is None:
        raise ValueError("cannot widen using a nonexistent successor")
    if state["tail"] is not None and gate is True:
        raise ValueError("cannot open a third physical block")
    if gate is None and not state["tail_usable"]:
        raise ValueError("unresolved native spawn gate; need an audited observation")
    return offers + ((2*b,) if gate or state["tail_usable"] else ())


class Journal:
    """One worker/shard. Atomic complete sibling sets, not partial curves."""
    def __init__(self, path, identity):
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS identity (k INTEGER PRIMARY KEY, v TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS anchors (k TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                                                 data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS paths (k TEXT PRIMARY KEY, data TEXT NOT NULL);
        """)
        ident = canonical([VERSION, identity])
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO identity VALUES (1,?)", (ident,))
            if self.db.execute("SELECT v FROM identity WHERE k=1").fetchone() != (ident,):
                raise ValueError("shard identity differs (code/weights/stack/hardware/manifest)")

    def has_anchor(self, key, sig):
        row = self.db.execute("SELECT fingerprint FROM anchors WHERE k=?", (key,)).fetchone()
        if row and row[0] != sig:
            raise ValueError("replayed mother snapshot/offer set differs; no sibling reuse")
        return row is not None

    def save_anchor(self, key, sig, data):
        with self.db:
            self.db.execute("INSERT INTO anchors VALUES (?,?,?)", (key, sig, canonical(data)))

    def finish(self, key, data):
        with self.db:
            self.db.execute("INSERT INTO paths VALUES (?,?)", (key, canonical(data)))

    def done(self, key):
        return self.db.execute("SELECT 1 FROM paths WHERE k=?", (key,)).fetchone() is not None

    def close(self):
        self.db.close()


def run_mother(be, journal, *, model, task, path):
    """Stream all legal complete suffixes; bounded to one sibling group here.

    `be.open_mother` and `be.fork_candidate` are context managers. `snapshot`
    returns pre-action metadata and an identity fingerprint including sampler,
    actual physical cache, dirty bits and generation RNG. `terminal_result`
    returns final *non-special* N, reason, scorer result and output digest.
    Backend must synchronize before returning physical timing receipts.
    """
    if path not in PATHS or model not in BLOCK:
        raise ValueError("unregistered model/path")
    b = BLOCK[model]
    path_key = canonical([model, task["index"], task["task_id"], task["seed"], path])
    if journal.done(path_key):
        return
    wall = perf_counter()
    with be.open_mother(task, path) as mother:
        step = 0
        while True:
            # native and flow use their original runner, not V1 B/2B aliases.
            offer = random_offer(b, task["seed"], step) if path == "uniform" else None
            mother_bill = be.advance_mother(mother, path, offer)
            state = be.snapshot(mother)
            step += 1
            offers = legal_offers(state, b)
            if not offers:
                journal.finish(path_key, dict(steps=step, terminal=be.terminal_result(mother),
                    last_mother_bill=mother_bill, offer=offer, elapsed_this_attempt_s=perf_counter()-wall))
                return
            key = canonical([path_key, step])
            sig = canonical([state["fingerprint"], state, offers, offer])
            if journal.has_anchor(key, sig):
                continue
            fork_wall = perf_counter()
            with ExitStack() as stack:
                lanes = {q: stack.enter_context(be.fork_candidate(mother)) for q in offers}
                if any(be.snapshot(s)["fingerprint"] != state["fingerprint"] for s in lanes.values()):
                    raise ValueError("candidate bridge is not a lossless fork")
                active = dict(lanes)
                total = {q: {k: 0 for k in COUNTERS} for q in offers}
                first, final = {}, {}
                rounds = 0
                branch_wall = perf_counter()
                while active:
                    actions = [(lane, b//2 if rounds else q) for q, lane in active.items()]
                    bills = list(be.step_many(actions, target_rows=512))
                    if len(active) != len(bills):
                        raise ValueError("incomplete per-lane batch receipts")
                    for (q, lane), bill in zip(tuple(active.items()), bills):
                        if any(type(bill[k]) is not int or bill[k] < 0 for k in COUNTERS):
                            raise ValueError("invalid physical work receipt")
                        if bill["decoder_f"] + bill["encoder_f"] < 1:
                            raise ValueError("budget decision without observed forward")
                        if not rounds:
                            first[q] = dict(bill)
                        for k in COUNTERS:
                            total[q][k] += bill[k]
                        if be.finished(lane):
                            result = be.terminal_result(lane)
                            n = result["final_non_special"] - state["irrevocable_non_special"]
                            if n < 0 or result["reason"] not in ("eos", "cap"):
                                raise ValueError("invalid terminal label; do not publish")
                            f = total[q]["decoder_f"] + total[q]["encoder_f"]
                            final[q] = dict(outcome=result, work=total[q], numerator=n,
                                            denominator=f, suffix_tpf=n/f)
                            del active[q]
                    rounds += 1
                be.synchronize()
                elapsed = perf_counter()-branch_wall
            if be.snapshot(mother) != state:
                raise ValueError("sibling execution mutated the mother")
            journal.save_anchor(key, sig, dict(state=state, mother_offer=offer, mother_bill=mother_bill,
                offers=offers, first=first, final=final, continuation=b//2,
                fork_and_identity_s=branch_wall-fork_wall, branch_wall_s=elapsed, rounds=rounds))
