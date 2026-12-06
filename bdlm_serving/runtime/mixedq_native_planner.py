"""Optional native price-vector generation for LLaDA's five-budget scheduler."""
import ctypes as C
from importlib.util import module_from_spec, spec_from_file_location
from functools import partial
from math import isfinite
from os import environ
from pathlib import Path
from struct import Struct
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np

from bdlm_serving.methods.t2t.unified_rows import Block

from .mixedq_budget_solver import Action, _best_price_vector, _numpy_price_vectors, _rank_price_vectors, solve_priced


_LANES = 5
_MAX_VECTORS = 4*(14+3)
_RECORD = Struct("=dii")
_DTYPE = np.dtype([("gain", np.float64), ("rows", np.int32), ("flags", np.int32)])
NATIVE_QUOTE_FIELDS = 7
_NUMERIC_STATE_FIELDS = 9
# Python position objects shared by batched quoting and paid-block capture.
POSITION_KEYS = tuple(range(4096))


def _load_quote_module(library):
    spec = spec_from_file_location("_mixedq_quote_state", Path(library).resolve(strict=True))
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the native LLaDA quote extension")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module, "QUOTE_FIELDS", None) != NATIVE_QUOTE_FIELDS:
        raise ImportError("native LLaDA quote buffer ABI mismatch")
    return module


def load_native_budget_validator(library):
    module = _load_quote_module(library)
    if getattr(module, "ORDERED_BUDGET_VALIDATOR", None) != 1:
        raise ImportError("native LLaDA ordered budget validator ABI mismatch")
    return module.validate_ordered_budget


def load_native_paid_block(library):
    module = _load_quote_module(library)
    if getattr(module, "PACKED_PAID_HEAD", None) != 1:
        raise ImportError("native LLaDA paid block ABI mismatch")
    factory = _native_span_block if environ.get("SCHEDULER_NATIVE_PAID_SPAN") == "1" else Block
    return partial(module.snapshot_paid_block, POSITION_KEYS, factory)


def _native_span_block(start, size, masks, dirty, resident):
    """Consume the exact int position keys and frozensets built by live_head_bits."""
    if (type(start) is not int or start < 0 or type(size) is not int or not 1 <= size <= 32
            or type(masks) is not frozenset or type(dirty) is not frozenset
            or type(resident) is not frozenset):
        raise ValueError("invalid native paid block")
    # Only snapshot_paid_block uses this factory, with our immutable position
    # key table and sets built by iterating the validated interval in C++.
    block = object.__new__(Block)
    object.__setattr__(block, "start", start)
    object.__setattr__(block, "size", size)
    object.__setattr__(block, "masks", masks)
    object.__setattr__(block, "dirty", dirty)
    object.__setattr__(block, "resident", resident)
    return block


def load_native_quote_state(library, *, live_head=False, numeric_menus=False, numeric_columns=False,
                            numeric_joint=False, numeric_eos=False, batched_quote=False, packed_paid_head=False):
    module = _load_quote_module(library)
    if numeric_menus:
        if getattr(module, "NUMERIC_MENUS", None) != 1:
            raise ImportError("native LLaDA numeric menu ABI mismatch")
        if numeric_columns and getattr(module, "NUMERIC_STATE_FIELDS", None) != _NUMERIC_STATE_FIELDS:
            raise ImportError("native LLaDA numeric state column ABI mismatch")
        if numeric_joint and getattr(module, "NUMERIC_JOINT_MENU", None) != 1:
            raise ImportError("native LLaDA joint menu ABI mismatch")
        if numeric_eos and getattr(module, "NUMERIC_EOS_MENU", None) != 1:
            raise ImportError("native LLaDA EOS menu ABI mismatch")
        if batched_quote and getattr(module, "BATCHED_QUOTE", None) != 1:
            raise ImportError("native LLaDA batched quote ABI mismatch")
        if packed_paid_head and getattr(module, "PACKED_PAID_HEAD", None) != 1:
            raise ImportError("native LLaDA packed paid head ABI mismatch")
        return module.numeric_menus
    if live_head:
        if getattr(module, "LIVE_HEAD", None) != 1:
            raise ImportError("native LLaDA live-head quote ABI mismatch")
        return lambda ready, cache, scratch: module.cache_hits(ready, cache, scratch, True)
    return module.cache_hits


class NumericPriceChoice(NamedTuple):
    rows: int
    time_receipt: dict
    offers: list[int]
    paid_rows: list[int]
    gains: list[float]


class NumericPriceMenus:
    """One reusable FIFO buffer shared by the native quote and price paths."""

    def __init__(self, n, *, column_state=False, reuse_workspace=False):
        self.n = n
        self.rows = bytearray(n*_LANES*_RECORD.size)
        self.offers = bytearray(n*_LANES)
        self.state_columns = tuple([None]*n for _ in range(_NUMERIC_STATE_FIELDS)) if column_state else None
        self.price_workspace = None
        if reuse_workspace:
            self.price_workspace = ((C.c_char*len(self.rows)).from_buffer(self.rows),
                                    (C.c_uint8*(_MAX_VECTORS*n))())

    def row_floor(self):
        return int(np.frombuffer(self.rows, dtype=_DTYPE)["rows"][::_LANES].sum())

    def set_menu(self, index, ordered, record):
        start = index*_LANES
        self.rows[start*_RECORD.size:(start+_LANES)*_RECORD.size] = record
        self.offers[start:start+_LANES] = bytes(a.offer for a in ordered).ljust(_LANES, b"\0")

    def set_state(self, index, metadata):
        for column, value in zip(self.state_columns, metadata, strict=True):
            column[index] = value

    def legal_menus(self):
        rows = np.frombuffer(self.rows, dtype=_DTYPE).reshape(self.n, _LANES).tolist()
        offers = np.frombuffer(self.offers, dtype=np.uint8).reshape(self.n, _LANES).tolist()
        return tuple(tuple(Action(offer, count, gain, flags)
                           for offer, (gain, count, flags) in zip(lanes, menu, strict=True) if count)
                     for lanes, menu in zip(offers, rows, strict=True))

    def actions(self, records, picks):
        request = np.arange(self.n)
        offers = np.frombuffer(self.offers, dtype=np.uint8).reshape(self.n, _LANES)[request, picks]
        return tuple(Action(offer, rows, gain, flags)
                     for offer, (gain, rows, flags) in zip(offers.tolist(), records[request, picks].tolist(),
                                                          strict=True))

    def selected_columns(self, records, picks, total, timing):
        request = np.arange(self.n)
        offers = np.frombuffer(self.offers, dtype=np.uint8).reshape(self.n, _LANES)[request, picks]
        chosen = records[request, picks]
        paid = chosen["rows"]
        if (paid <= 0).any() or paid.sum() != total:
            raise RuntimeError("numeric price plan chose padding or changed the bill")
        return NumericPriceChoice(total, timing, offers.tolist(), paid.tolist(), chosen["gain"].tolist())


class NativePricePlanner:
    def __init__(self, library, *, group_equivalent=False, unique_candidates=False, bracket_only=False, profile=False):
        handle = C.CDLL(str(Path(library).resolve(strict=True)))
        abi = handle.bdlm_price_candidate_abi
        abi.argtypes = ()
        abi.restype = C.c_int
        if abi() != 1:
            raise ValueError("native price planner ABI mismatch")
        if sum((group_equivalent, unique_candidates, bracket_only)) > 1:
            raise ValueError("choose one native candidate ablation")
        if bracket_only:
            self.search = handle.bdlm_price_bracket_candidates
        elif unique_candidates:
            self.search = handle.bdlm_price_unique_candidates
        elif group_equivalent:
            self.search = handle.bdlm_price_grouped_candidates
        else:
            self.search = handle.bdlm_price_candidates
        self.search.argtypes = (C.c_char_p, C.c_size_t, C.c_int, C.c_int64, C.POINTER(C.c_uint8), C.c_size_t)
        self.search.restype = C.c_int
        self.packed_menus = {}
        self.unique_candidates = unique_candidates
        self.probes_per_mask = 3 if bracket_only else 13
        self.profile = profile
        self.profile_receipt = None

    def _pack_menu(self, menu):
        identity = id(menu)
        hit = self.packed_menus.get(identity)
        if hit is not None:
            return hit[1:]
        if (not 1 <= len(menu) <= _LANES
                or any(not 1 <= a.rows <= 64 or not 0 <= a.flags <= 3
                       or not isfinite(a.gain) or a.gain < 0 for a in menu)):
            return None, None
        ordered = tuple(sorted(menu, key=lambda a: a.rows))
        record = b"".join(_RECORD.pack(a.gain, a.rows, a.flags) for a in ordered)
        record = record.ljust(_LANES*_RECORD.size, b"\0")
        if len(self.packed_menus) < 8192:
            self.packed_menus[identity] = (menu, ordered, record)
        return ordered, record

    def solve(self, menus, *, row_limit, lookup, audit=False):
        self.profile_receipt = None
        start = perf_counter_ns() if self.profile else 0
        if 1 <= len(menus) <= 512 and 1 <= row_limit <= (1 << 63)-1:
            ordered, records = zip(*(self._pack_menu(menu) for menu in menus), strict=True)
            if None not in records:
                return self._solve(ordered, b"".join(records), len(ordered), row_limit, lookup, audit, start)
        return solve_priced(menus, row_limit=row_limit, lookup=lookup, pack_records=True)

    def solve_numeric(self, batch, *, row_limit, lookup, audit=False, preferred=None):
        self.profile_receipt = None
        start = perf_counter_ns() if self.profile else 0
        if preferred is None:
            return self._solve(None, batch.rows, batch.n, row_limit, lookup, audit, start, batch=batch)
        records = np.frombuffer(batch.rows, dtype=_DTYPE).reshape(batch.n, _LANES)
        offers = np.frombuffer(batch.offers, dtype=np.uint8).reshape(batch.n, _LANES)
        preferred = np.asarray(preferred, dtype=np.uint8)[:, None]
        boosted = (offers == preferred) & (records["rows"] > 0) & (preferred != 0)
        gains = records["gain"]
        original = records.copy()
        gains[boosted] += 1.
        try:
            return self._solve(None, batch.rows, batch.n, row_limit, lookup, audit, start, batch=batch,
                               reported_records=original)
        finally:
            gains[boosted] = original["gain"][boosted]

    def stage_widths(self, batch):
        return np.count_nonzero(
            np.frombuffer(batch.offers, dtype=np.uint8).reshape(batch.n, _LANES), axis=1).tolist()

    def _solve(self, menus, packed, n, row_limit, lookup, audit, start, *, batch=None,
               reported_records=None):
        if batch is not None and batch.price_workspace is not None:
            data, output = batch.price_workspace
        else:
            output = (C.c_uint8*(_MAX_VECTORS*n))()
            data = (C.c_char*len(packed)).from_buffer(packed) if batch is not None else packed
        packed_at = perf_counter_ns() if self.profile else 0
        count = self.search(data, len(packed), n, row_limit, output, len(output))
        searched_at = perf_counter_ns() if self.profile else 0
        if count == -2:
            return None, {"over_capacity": 1}
        if not 0 <= count <= _MAX_VECTORS:
            raise RuntimeError(f"native price candidate generator returned {count}")
        vectors = np.frombuffer(output, dtype=np.uint8, count=count*n).reshape(count, n)
        records = np.frombuffer(packed, dtype=_DTYPE).reshape(n, _LANES)
        if audit:
            width = int((records["rows"] > 0).sum(axis=1).max())
            rows, gains, flags = (records[k][:, :width] for k in ("rows", "gain", "flags"))
            expected = list(_numpy_price_vectors(rows, gains, flags, rows > 0, row_limit,
                                                 probes_per_mask=self.probes_per_mask))
            if self.unique_candidates:
                expected = [np.frombuffer(keys, dtype=np.uint8) for keys in
                            dict.fromkeys(np.asarray(v, dtype=np.uint8).tobytes() for v in expected)]
            if len(expected) != count or (count and not np.array_equal(vectors, expected)):
                raise RuntimeError("native and NumPy price candidate order or choice changed")
        picked = records[np.arange(n), vectors]
        totals = picked["rows"].sum(axis=1)
        flags = np.bitwise_or.reduce(picked["flags"], axis=1)
        gains = picked["gain"].sum(axis=1)
        candidates = {}
        for total, flag, gain, vector in zip(totals, flags, gains, vectors, strict=True):
            key, value = (int(total), int(flag)), float(gain)
            if key not in candidates or value > candidates[key][0]:
                candidates[key] = value, vector
        deduped_at = perf_counter_ns() if self.profile else 0
        reported = records if reported_records is None else reported_records
        if batch is not None and batch.state_columns is not None:
            best, coverage = _best_price_vector(candidates, lookup)
            if best is None:
                decision = None, coverage
            else:
                total, _, _, timing, picks = best
                decision = batch.selected_columns(reported, picks, total, timing), coverage
        else:
            decision = _rank_price_vectors(menus, candidates, lookup,
                                           materialize=(None if batch is None else
                                                        lambda picks: batch.actions(reported, picks)))
        if self.profile:
            ranked_at = perf_counter_ns()
            self.profile_receipt = dict(
                packed_ms=(packed_at-start)/1e6,
                candidate_ms=(searched_at-packed_at)/1e6,
                aggregate_ms=(deduped_at-searched_at)/1e6,
                rank_ms=(ranked_at-deduped_at)/1e6,
                candidates=count, scored_cells=len(candidates))
        return decision
