"""Lossless, per-mother-path block history. The archive stores ASCII in JSONL.

One tape per path and role, with no dependency on other files or probe arms.
Input IDs are sampler IDs before the candidate decision, never re-tokenized.
"""
import base64
from operator import index
import zlib


VERSION = "block-tape-v1"
FIELDS = ("accepted", "dirty", "eligible", "initialized")


def _v(x):
    x = index(x)
    if x < 0:
        raise ValueError("negative unsigned field")
    out = bytearray()
    while x >= 128:
        out.append(128 | (x & 127))
        x >>= 7
    out.append(x)
    return out


def _get(it):
    n = 0
    for shift in range(0, 64, 7):
        b = next(it)
        n |= (b & 127) << shift
        if b < 128:
            return n
    raise ValueError("invalid varint")


def _flags(bits, n):
    if bits is None:
        return None
    bits = tuple(bits)
    if len(bits) != n or any(x not in (False, True) for x in bits):
        raise ValueError("expected one boolean per valid physical row")
    return sum(1 << i for i, b in enumerate(bits) if b)


def _patch(src, dst):
    diffs = [(p, t) for p, (old, t) in enumerate(zip(src, dst)) if old != t]
    data = _v(len(diffs))
    prev = -1
    for p, t in diffs:
        data += _v(p - prev - 1) + _v(t)
        prev = p
    return data


def _pack(raw):
    compressed = zlib.compress(raw, 1) if len(raw) >= 20 else b""
    zipped = bool(compressed) and len(compressed) < len(raw)
    return ("z" if zipped else "u") + base64.b64encode(compressed if zipped else raw).decode().rstrip("=")


class BlockReplay:
    """Replay decision records in file order; head and tail have independent cursors."""
    def __init__(self, mask_id):
        self.mask_id = index(mask_id)
        self.last = {}

    def read(self, packet, role="head"):
        old = self.last.get(role)
        if packet == "=":
            if old is None:
                raise ValueError("repeat without a base frame")
            return old
        if not packet or packet[0] not in ("z", "u"):
            raise ValueError("unknown packet")
        raw = base64.b64decode(packet[1:] + "=" * (-len(packet[1:]) % 4), validate=True)
        it = iter(zlib.decompress(raw) if packet[0] == "z" else raw)
        try:
            mode = next(it)
            if mode not in (0, 1, 2) or old is None and mode == 0:
                raise ValueError("bad or missing base frame")
            if mode:
                start, length = _get(it), _get(it)
                ids = [self.mask_id] * length
            else:
                start, ids = old[0], list(old[1])
                length = len(ids)
            if not (0 < length <= 4096):
                raise ValueError("unexpected physical width")
            if mode == 2:
                ids[:] = [_get(it) for _ in range(length)]
            else:
                pos = -1
                for _ in range(_get(it)):
                    pos += 1 + _get(it)
                    if pos >= length:
                        raise ValueError("delta outside valid block")
                    ids[pos] = _get(it)
            known, changed = next(it), next(it)
            if known >> len(FIELDS) or changed & ~known:
                raise ValueError("invalid position flags")
            flags = []
            for j in range(len(FIELDS)):
                base = old[2][j] if not mode else None
                value = None
                if known & (1 << j):
                    value = base or 0
                    if changed & (1 << j):
                        value ^= int.from_bytes(bytes(next(it) for _ in range((length+7)//8)), "little")
                    if value.bit_length() > length:
                        raise ValueError("bits past block end")
                flags.append(value)
            if next(it, None) is not None:
                raise ValueError("trailing block history bytes")
        except (StopIteration, RuntimeError) as exc:
            raise ValueError("truncated block history") from exc
        frame = (start, tuple(ids), tuple(flags))
        self.last[role] = frame
        return frame


class BlockTape:
    """Encode and check every emitted record against the observed CPU data."""
    def __init__(self, mask_id):
        self.mask_id = index(mask_id)
        self.check = BlockReplay(mask_id)

    def capture(self, start, ids, accepted=None, dirty=None, eligible=None, role="head",
                initialized=None):
        start = index(start)
        ids = tuple(map(index, ids))
        n = len(ids)
        if not (0 < n <= 4096) or start < 0 or any(t < 0 for t in ids):
            raise ValueError("invalid physical block or token ID")
        flags = tuple(_flags(x, n) for x in (accepted, dirty, eligible, initialized))
        before = self.check.last.get(role)
        frame = (start, ids, flags)
        if frame == before:
            packet = "="
        else:
            full = before is None or (before[0], len(before[1])) != (start, n)
            if full:
                sparse = _patch((self.mask_id,) * n, ids)
                dense = b"".join(_v(t) for t in ids)
                mode = 2 if len(dense) < len(sparse) else 1
                raw = bytearray([mode]) + _v(start) + _v(n) + (dense if mode == 2 else sparse)
            else:
                raw = bytearray([0]) + _patch(before[1], ids)
            changed, payload = 0, bytearray()
            known = sum(1 << j for j, val in enumerate(flags) if val is not None)
            for j, val in enumerate(flags):
                base = None if full else before[2][j]
                if val is not None and (val ^ (base or 0)):
                    changed |= 1 << j
                    payload += (val ^ (base or 0)).to_bytes((n+7)//8, "little")
            packet = _pack(raw + bytes([known, changed]) + payload)
        if self.check.read(packet, role) != frame:
            raise ValueError("lossy block history encountered")
        return packet
