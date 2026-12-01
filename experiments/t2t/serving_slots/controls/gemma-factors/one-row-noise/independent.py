"""Independent evidence gate; execute on n164, with the pinned code locally staged for CPU probe."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def receipts(p):
    seal = json.loads((p/"complete.json").read_bytes())
    assert (p/"pipeline.exit").read_text().split() == ["0", "0"]
    assert seal["count"] == 6
    r = json.loads((p/"one-tick-registration.json").read_bytes())
    parent = Path(r["parent_path"])
    assert sha256((parent/"complete.json").read_bytes()).hexdigest() == r["parent_seal"] == seal["parent_seal"]
    layers, repayments, pairs = 0, 0, 0
    for cfg in r["panel"]:
        idx = cfg["index"]
        paths = (parent/"raw"/f"strict-{idx:02}.json", p/"raw"/f"treatment-{idx:02}.json")
        digests = (cfg["stock_raw_sha"], seal["treatment_sha"][str(idx)])
        stock, tr = [json.loads(read(path, digest)) for path, digest in zip(paths, digests)]
        a, b = stock["raw"], tr["raw"]
        assert a["identity"] == b["identity"] and a["prompt"] == b["prompt"]
        for raw in (a,b):
            assert not raw["error"] and raw["provenance"]["uuid"] == seal["uuid"]
            assert raw["provenance"]["source_sha256"] == r["source_sha"]
            assert all(raw["provenance"][k] == b["provenance"][k] for k in
                       ("commit", "profile", "offer", "cap", "torch", "transformers", "checkpoint_manifest"))
        marks = {m["tick"]:m for m in tr["marks"]}
        first = min(marks)
        assert all(a[k][:first] == b[k][:first] for k in ("events","decoder","argmax"))
        assert not tr["outstanding"] and len(marks) == len(tr["marks"])
        state, seen, debt, last, head = set(), set(), set(), set(), -1
        for tick,e in enumerate(b["events"]):
            c, = e["parts"]
            if head != e["ordinal"]:
                assert not debt
                state, seen, last, head = set(), set(), set(), e["ordinal"]
            assert e["head_initialized_before"] == len(seen)
            assert e["head_mask_before"] == 256-len(state)
            pos,ids = b["decoder"][tick]
            assert e["positions"] == pos and len(pos) == len(ids) == e["q"] <= 32
            base = len(b["prompt"]) + 256*head
            local = {i-base for i in pos}
            assert debt == set(c["dirty_before"])
            if tick in marks:
                m = marks[tick]
                delayed, cold = m["delay"], m["cold"]
                assert delayed == min(last & debt) and cold == min(set(range(256))-seen)
                assert delayed not in state and len(debt) == 32 and local == (debt-{delayed}) | {cold}
                assert c["sampled"] == [cold]
                # WaveKV.live is sorted previous physical rows plus this call's rows.
                bank = sorted(seen | local)
                assert delayed in bank and delayed not in local
                assert sorted(w[0] for w in m["hidden_layers"]) == list(range(30))
                for layer, pref, col, physical_k in m["hidden_layers"]:
                    assert col == pref + bank.index(delayed)
                    assert physical_k == pref + len(bank)-1
                    layers += 1
                p2,i2 = b["decoder"][tick+1]
                assert m["repaid_tick"] == tick+1 and tick+1 not in marks
                assert b["events"][tick+1]["ordinal"] == head
                assert base+delayed in p2 and i2[p2.index(base+delayed)] == m["delayed_id"]
                assert m["repaid_layers"] == list(range(30))
                repayments += 1
            else:
                assert debt <= local
            update = set(c["admitted"]) | set(c["revoked"]) | set(c["input_changed"])
            debt = (debt-local) | update
            assert debt == set(c["dirty_after"])
            new_state = (state | set(c["admitted"])) - set(c["revoked"])
            last = (set(c["input_changed"]) & set(c["sampled"])) - state - new_state - (
                set(c["admitted"]) | set(c["revoked"]) | set(c["edited"]))
            state = new_state
            seen |= local
        assert not debt
        pairs += 1
    return dict(pairs=pairs, excluded_layers=layers, repaid=repayments, source=r["runner_sha"])


def read(path, digest):
    data = path.read_bytes()
    assert data[-1:] == b"\n" and sha256(data[:-1]).hexdigest() == digest
    return data


if __name__ == "__main__":
    print(json.dumps(receipts(Path(sys.argv[1])), sort_keys=True))
