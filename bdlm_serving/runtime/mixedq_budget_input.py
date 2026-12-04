"""Versioned decoder-wave budget input. Runtime execution never chooses a tier."""

from dataclasses import dataclass
import json
from pathlib import Path


class InvalidBudgetVector(ValueError):
    """The proposed wave cannot execute and has not been consumed."""


@dataclass(frozen=True)
class ReadyBudget:
    rid: str
    revision: int
    initial_q: int
    may_execute_2b: bool


@dataclass(frozen=True)
class BudgetGrant:
    rid: str
    revision: int
    q: int
    permit_head_only_2b: bool = False


@dataclass(frozen=True)
class BudgetVector:
    wave: int
    grants: tuple


@dataclass(frozen=True)
class OrderedBudgetVector:
    """An in-process vector of (request ID, revision, Q) in decoder roster order."""
    wave: int
    grants: tuple


def validate_ordered_vector(wave, ready, vector, tiers, *, native_validator=None):
    """Check a synchronous planner's vector against the actual live decoder roster."""
    if (type(vector) is not OrderedBudgetVector or type(vector.wave) is not int or vector.wave != wave
            or type(vector.grants) is not tuple or len(vector.grants) != len(ready)):
        raise InvalidBudgetVector(f"expected an ordered budget vector for decoder wave {wave}")
    if native_validator is not None:
        offers = native_validator(ready, vector.grants, tiers)
        if offers is not None:
            return offers
    seen = set()
    offers = []
    max_q = tiers[-1]
    for live, grant in zip(ready, vector.grants, strict=True):
        if type(grant) is not tuple or len(grant) != 3:
            raise InvalidBudgetVector("malformed ordered budget grant")
        rid, revision, q = grant
        state = live.state
        if type(rid) is not str or rid in seen:
            raise InvalidBudgetVector("duplicate or malformed budget grant")
        if rid != state.spec.request_id or type(revision) is not int or revision != state.ctrl.version:
            raise InvalidBudgetVector(f"budget grant for {rid!r} has no matching live state revision or roster position")
        if type(q) is not int or q not in tiers:
            raise InvalidBudgetVector(f"invalid Q grant for {rid!r}")
        if q == max_q and not state.may_execute_2b():
            raise InvalidBudgetVector(f"2B cannot execute at the current revision of {rid!r}")
        seen.add(rid)
        offers.append(q)
    return offers


def align_vector(wave, ready, vector, tiers):
    """Reject the entire vector before any request enters a paid decoder step."""
    if (not isinstance(vector, BudgetVector) or type(vector.wave) is not int or vector.wave != wave
            or not isinstance(vector.grants, tuple)):
        raise InvalidBudgetVector(f"expected budget vector for decoder wave {wave}")
    owned = {item.rid: item for item in ready}
    if len(owned) != len(ready):
        raise InvalidBudgetVector("ready requests must have distinct IDs")
    by_rid = {}
    for grant in vector.grants:
        if not isinstance(grant, BudgetGrant) or type(grant.rid) is not str or grant.rid in by_rid:
            raise InvalidBudgetVector("duplicate or malformed budget grant")
        expected = owned.get(grant.rid)
        if expected is None or type(grant.revision) is not int or grant.revision != expected.revision:
            raise InvalidBudgetVector(f"budget grant for {grant.rid!r} has no matching live state revision")
        if (type(grant.q) is not int or grant.q not in tiers
                or type(grant.permit_head_only_2b) is not bool
                or (grant.permit_head_only_2b and grant.q != tiers[-1])):
            raise InvalidBudgetVector(f"invalid Q grant for {grant.rid!r}")
        if grant.q == tiers[-1] and not expected.may_execute_2b and not grant.permit_head_only_2b:
            raise InvalidBudgetVector(f"2B cannot execute at the current revision of {grant.rid!r}")
        by_rid[grant.rid] = grant
    if by_rid.keys() != owned.keys():
        raise InvalidBudgetVector(f"missing grants in decoder wave {wave}")
    return tuple(by_rid[item.rid] for item in ready)


class BudgetTrace:
    """Explicit per-RID offers at each committed revision, then a registered Q."""

    def __init__(self, requests, tiers, *, request_contract=None):
        if not isinstance(requests, dict) or not requests:
            raise InvalidBudgetVector("budget trace needs at least one registered request")
        self.requests = {}
        for rid, entry in requests.items():
            if (type(rid) is not str or not rid or not isinstance(entry, dict)
                    or not {"prefix", "after"} <= entry.keys()
                    or entry.keys() - {"prefix", "after", "permit_head_only_2b"}):
                raise InvalidBudgetVector("malformed request in budget trace")
            prefix, after = entry["prefix"], entry["after"]
            permit = entry.get("permit_head_only_2b", False)
            if (not isinstance(prefix, list) or type(permit) is not bool
                    or any(type(q) is not int or q not in tiers for q in (*prefix, after))):
                raise InvalidBudgetVector(f"invalid budget schedule for {rid!r}")
            self.requests[rid] = tuple(prefix), after, permit
        self.max_q = tiers[-1]
        self.request_contract = request_contract

    @classmethod
    def from_file(cls, path, tiers):
        def unique_keys(items):
            obj = {}
            for key, value in items:
                if key in obj:
                    raise InvalidBudgetVector(f"duplicate budget trace key {key!r}")
                obj[key] = value
            return obj

        source = json.loads(Path(path).read_text(), object_pairs_hook=unique_keys)
        if (not isinstance(source, dict) or not {"schema", "requests"} <= source.keys()
                or source.keys() - {"schema", "requests", "request_contract"}
                or source["schema"] != "mixedq-budget-trace-v1"):
            raise InvalidBudgetVector("invalid budget trace schema")
        contract = source.get("request_contract")
        if contract is not None and (type(contract) is not str or not contract):
            raise InvalidBudgetVector("invalid request contract name")
        return cls(source["requests"], tiers, request_contract=contract)

    def __call__(self, wave, ready):
        grants = []
        for item in ready:
            if item.rid not in self.requests:
                raise InvalidBudgetVector(f"no external budget trace for active request {item.rid!r}")
            prefix, after, permit = self.requests[item.rid]
            q = prefix[item.revision] if item.revision < len(prefix) else after
            grants.append(BudgetGrant(item.rid, item.revision, q, permit and q == self.max_q))
        return BudgetVector(wave, tuple(grants))

    def max_offer(self, rid):
        """A registered request's decoder row bound across all revisions."""
        try:
            prefix, after, _ = self.requests[rid]
        except KeyError as exc:
            raise InvalidBudgetVector(f"no external budget trace for request {rid!r}") from exc
        return max((*prefix, after))
