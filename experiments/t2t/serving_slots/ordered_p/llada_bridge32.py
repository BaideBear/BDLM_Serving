"""Strong Flow W1 B32 bridge. The stock loop owns every ordinary transaction.

L moves one successor sample before retirement; D labels the normal cold
boundary transaction with the same grant. L does not use D at missed tails.
"""
import ast
from dataclasses import asdict, dataclass
import hashlib
from inspect import unwrap
import json

B = 32
CAP = 2048
PROFILE = dict(confidence_threshold=.45, editing_threshold=.50, max_post_steps=16)
SOURCE = "llada-q32-stock-flow-w1-mask-a1a3-grid90-v1"
REG_SHA = "10777a552270a36ad0bb7ef9587defbd3eadfe5c5c361bf352a73f702447e0c0"
SUMMARY_SHA = "afa9f9671446fb467f939aa59fe15e66287363a09c09ad5936441549dd7b31f3"
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
FLOW_SHA = "4cdc5a850174b6fe6de4af9f869d81923da09508e0facb74ce7f6503a2ecd9b1"
UPSTREAM = {
    "flowblock_packed.py": "7445d6865bfd9199795be8535546a49e1f9452f4a8b900e10317d5c6256b74ac",
    "generate_uniform.py": "ab8ac8d633eeb86736ee68a79dd2136a4a9b6d7a7d35ab8dc020c1c784ea3165",
    "utils.py": "a1e6751397180a30ef07e653c13f96ff173ca235e67c3135584439cc5c30b016",
}


class BridgeFailure(RuntimeError):
    """No receipt or fallback is valid after a failed bridge gate."""


def require(condition, message):
    if not condition:
        raise BridgeFailure(message)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode())


def verified_source(path):
    for name, expected in UPSTREAM.items():
        require((path / name).is_file(), f"Missing pinned stock source: {name}")
        require(sha((path / name).read_bytes()) == expected, f"Stock source drift: {name}")
    return path / "flowblock_packed.py"


def bridge_generate(path, stock_generate, before, after):
    """Insert exactly two observation/admission hooks into the pinned W1 loop."""
    source = path.read_bytes()
    require(sha(source) == UPSTREAM["flowblock_packed.py"], "Packed loop source drift")
    method, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
               and n.name == "flowblock_joint_generate_packed"]
    loop, = [n for n in method.body if isinstance(n, ast.While)]
    gather, = [i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
               and ast.unparse(n.targets[0]) == "seq_idx"]
    require(ast.unparse(loop.body[-1]) == "spawn_all()", "Unexpected W1 boundary")
    loop.body[gather:gather] = ast.parse(
        "_bridge_before(step, int(o_start.item()), x.data, kv_cache.past_key_values, "
        "int(o_blk.item()), blk_steps, blk_post_edit, blk_finished, blk_frontier)"
    ).body
    loop.body.extend(ast.parse(
        "_bridge_after(step, int(o_start.item()), x.data, "
        "bool(done.item()), int(commit_ptr.item()))"
    ).body)
    ns = dict(unwrap(stock_generate).__globals__, _bridge_before=before, _bridge_after=after)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(path), "exec"), ns)
    return ns[method.name]


@dataclass(frozen=True)
class Geometry:
    prompt: int
    cap: int

    def __post_init__(self):
        require(type(self.prompt) is int and self.prompt > 0 and
                type(self.cap) is int and self.cap > 0, "Invalid request geometry")

    @property
    def first(self):
        return self.prompt // B * B

    @property
    def end(self):
        return self.prompt + self.cap

    @property
    def padded(self):
        return (self.end + B - 1) // B * B

    def valid(self, head):
        require(self.first <= head < self.padded and head % B == 0, "Invalid block")
        return range(max(head, self.prompt), min(head+B, self.end))

    def full(self, head):
        return self.prompt <= head and head+B <= self.end and head % B == 0


def rows_at(head):
    return tuple(range(head, head+B))


def packed_visible(head, kv_len, dirty=(), *, early=False):
    """Physical packed columns, not logical positions for the final scratch tile."""
    limit = head+B if early else head
    scratch = kv_len-B
    dirty = set(dirty)
    require(head >= 0 and head % B == 0 and limit <= scratch, "Packed columns alias scratch")
    require(dirty <= (set(rows_at(head)) if early else set()), "Illegal dirty keys")
    return tuple(i for i in range(limit) if i not in dirty) + tuple(range(scratch, kv_len))


@dataclass(frozen=True)
class Offer:
    kind: str
    step: int
    parent: int
    target: int
    unresolved: int
    valid: int
    dirty: tuple


class Admission:
    def __init__(self, arm, geometry, mask, eos):
        require(arm in ("S", "L", "D"), "Invalid arm")
        self.arm, self.g, self.mask, self.eos = arm, geometry, mask, eos
        self.pending, self.opened, self.events = None, set(), []

    def _emit(self, offer, event, **details):
        self.events.append(dict(event=event, **asdict(offer), **details))

    def signal(self, step, head, before, after, *, retired, done):
        require(len(before) == len(after) == B, "Not a physical W1 head")
        if self.arm == "S" or done:
            return
        valid = self.g.valid(head)
        ids = [after[i-head] for i in valid]
        unresolved = ids.count(self.mask)
        target = head+B
        if self.arm == "L" and not retired and 0 < 4*unresolved <= len(valid):
            kind = "tail"
        elif self.arm == "D" and retired:
            kind = "boundary"
        else:
            return
        offer = Offer(kind, step, head, target, unresolved, len(valid),
                      tuple(head+i for i, (a, b) in enumerate(zip(before, after)) if a != b))
        # Stock W1's EOS guard includes the physical tile, not just valid output rows.
        if self.eos in after or not self.g.full(target) or target in self.opened:
            reason = ("eos" if self.eos in after else "not_full_successor"
                      if not self.g.full(target) else "already_opened")
            self._emit(offer, "ineligible", reason=reason)
            return
        require(self.pending is None, "Duplicate pending grant")
        self.pending = offer
        self._emit(offer, "signal")

    def consume(self, step, head, ids, grant):
        require(type(grant) is int and grant >= 0, "Invalid OPEN grant")
        offer, self.pending = self.pending, None
        if offer is None:
            return None
        base = offer.parent if offer.kind == "tail" else offer.target
        if step != offer.step+1 or head != base:
            reason = "expired"
        elif not self.g.full(offer.target) or tuple(ids) != (self.mask,)*B:
            reason = "not_full_cold_successor"
        elif offer.target in self.opened:
            reason = "duplicate"
        elif grant < B:
            reason = "insufficient_grant"
        else:
            reason = None
            self.opened.add(offer.target)
        self._emit(offer, "decision", grant=grant, decision_step=step, reason=reason)
        return offer if reason is None else None


PARENT_FIELDS = ("ids", "F", "Q", "prefill_Q", "logical", "writes", "steps",
                 "layers", "sdpa_widths", "calls", "official")


def parent_gate(stock, bridge, archived=None):
    """No fallback or comparison to a weaker S after a parent mismatch."""
    for field in PARENT_FIELDS:
        require(field in stock and field in bridge and stock[field] == bridge[field],
                f"Strong stock W1 parity failed: {field}")
        if archived is not None:
            require(field in archived and stock[field] == archived[field],
                    f"Archived .45 stock W1 drift: {field}")
    require(stock["ordinary"] == bridge["ordinary"] and not bridge["opens"]
            and not bridge["signals"], "S changed a stock transaction or used OPEN")
    return True


def pair_gate(s, l, d=None):
    if d is not None:
        for key in (*PARENT_FIELDS, "ordinary"):
            require(s[key] == d[key], f"D altered the normal stock boundary: {key}")
        require(all(e["kind"] == "boundary" for e in d["opens"]), "D used tail OPEN")
    if not l["opens"]:
        for key in (*PARENT_FIELDS, "ordinary"):
            require(s[key] == l[key], f"Unexposed L differs from S: {key}")
        return False
    require(all(e["kind"] == "tail" for e in l["opens"]), "L used boundary OPEN")
    first = l["opens"][0]
    at = first["after_step"]
    require(0 < at <= len(s["ordinary"]) and at < len(l["ordinary"]),
            "Missing ordinary witness for first OPEN")
    require(s["ordinary"][:at] == l["ordinary"][:at], "S/L pre-OPEN divergence")
    end = at
    while end < len(s["ordinary"]) and s["ordinary"][end]["head"] == first["parent"]:
        end += 1
    require(end > at and len(l["ordinary"]) >= end and
            s["ordinary"][at:end] == l["ordinary"][at:end],
            "L OPEN changed its still-live parent on the first exposed block")
    return True
