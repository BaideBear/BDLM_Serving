"""Seal only the formal S/D pairs in the Gemma Q64/Q128 boundary stream."""
import argparse
import json
import tarfile
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean


PANEL = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
SCORER = "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"
LANES = {
    64: (0, "GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1",
         "d021a02ced1262af73df84f0a294862cc71ce8f4346942478f589442ae6f26c0"),
    128: (1, "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff",
          "c997038ed7d12eb56ac686746808bb24017a1ccf2f83ae4904430b93d42d8385"),
}
BILLS = ("correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q")
REGISTRATIONS = {
    64: (6, "661cabe337b5b8ecd45ac97f7d1a63b6d82b4ced1d9e0fb7971f2ea5f29152e7"),
    128: (2, "82b21c17021e6894eb18dbfa1ab36147d4b1be81978857de0065c803caf77904"),
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def cohort(rows):
    out = dict(cases=len(rows), boundary_calls=sum(r["boundary_calls"] for r in rows),
               exposed=sum(bool(r["boundary_calls"]) for r in rows))
    for arm in ("S", "D"):
        rs = [r[arm] for r in rows]
        point = {k: sum(r[k] for r in rs) for k in BILLS}
        point.update(cases=len(rs), macro_TPF=mean(r["N"]/r["F"] for r in rs),
                     pooled_TE=point["N"]/point["decoder_Q"])
        out[arm] = point
    for a, b in (("S", "D"), ("D", "S")):
        out[a+"_only"] = sum(r[a]["correct"] and not r[b]["correct"] for r in rows)
    return out


def seal(root, mother_path=None):
    codes = (root/"exit").read_text().split()
    check(codes and all(c == "0" for c in codes), "Missing/nonzero process exit")
    reg_raw, stream = [(root/name).read_bytes() for name in ("registration.json", "gate.stream")]
    reg = json.loads(reg_raw)
    q, lane = reg["q"], reg["lane"]
    idx, uuid, controls = LANES[q]
    protocol = f"gemma-q{q}-p1of4-boundary-d-v1"
    ix = list(range(90))
    gate_ix = list(range(6))
    version, registered_sha = REGISTRATIONS[q]
    registered_protocol = f"gemma-q{q}-p1of4-boundary-d-v{version}"
    check(reg["protocol"] == registered_protocol and reg["p"] == [1,4] and reg["samples_sha256"] == PANEL
          and reg["scorer_sha256"] == SCORER and reg["physical_index"] == idx and lane == f"A{idx}"
          and reg["gpu"] == uuid and reg["controls"]["sha256"] == controls
          and reg["formal_indices"] == ix and reg["qualify_indices"] == gate_ix,
          "Registration mismatch")
    if mother_path is not None:
        check(sha256(reg_raw).hexdigest() == registered_sha, "Unexpected deployment registration")
        manifest = json.loads((root/"source-snapshot.manifest.json").read_bytes())
        check(manifest["run_id"] in (root.name,reg["run_id"]), "Wrong source snapshot")
        with tarfile.open(root/"source-snapshot.tar.gz","r:gz") as bundle:
            hashes = {}
            for entry in manifest["files"]:
                with bundle.extractfile(entry["archive"]) as f:
                    h = sha256(f.read()).hexdigest()
                check(h == entry["sha256"], "Corrupt source snapshot")
                hashes[(Path(entry["archive"]).name,h)] = True
            for name,h in reg["sources"].items():
                base = Path(name).name
                if (base,h) in hashes:
                    continue
                # Registration includes other-budget overlays not loaded by this lane.
                other = {"zero_factor.py","gemma_next_q64_arm.py"} if q==128 else {
                    "strong128.py","zero_factor128.py"}
                copy = root/"registered-only"/base
                check(base in other and copy.is_file() and sha256(copy.read_bytes()).hexdigest()==h,
                      f"Source snapshot/registration mismatch: {name}")
        raw = mother_path.read_bytes()
        check(sha256(raw).hexdigest() == controls, "Frozen control checksum")
        mother = json.loads(raw)
        check(mother["q"] == q and mother["p"] == [1,4]
              and set(mother["rows"]) == set(map(str,ix)), "Frozen control panel")
    events = [json.loads(line) for line in stream.splitlines()]
    expected = ["start"] + ["pair"]*6 + ["qualified", "start"] + ["pair", "formal_progress"]*90 + ["complete"]
    check([e["kind"] for e in events] == expected, "Partial, duplicated or reordered stream")
    for start, mode in ((events[0],"qualify"),(events[8],"formal")):
        check(start["mode"] == mode and start["lane"] == lane and start["protocol"] == protocol
              and start["gpu"] == start["physical_map"][str(idx)] == uuid and start["physical_index"] == idx
              and start["controls_sha"] == controls and start["q"] == q and start["p"] == [1,4],
              "Start/registration mismatch")
    check(events[7]["indices"] == gate_ix and events[7]["protocol"] == protocol
          and events[7]["summary"]["exposed_cases"] > 0, "Unexposed qualification gate")
    rows = []
    for i in ix:
        pair, progress = events[9+2*i:11+2*i]
        same = pair["s_mother"]
        check(pair["index"] == progress["index"] == pair["identity"]["index"] == i
              and progress["completed"] == i+1 and pair["identity"]["seed"] == 17000+i
              and pair["q"] == q and pair["p"] == [1,4] and set(same) == {
                  "input_equal", "ids_equal", "tape_equal", "positions_equal", "bills_equal"}
              and all(v is True for v in same.values()), "Unmatched frozen control")
        if i in gate_ix:
            check(pair == events[i+1], "Formal result differs from qualification")
        s, d = pair["s_bills"], pair["d_bills"]
        if mother_path is not None:
            check(all(s[k] == mother["rows"][str(i)][k] for k in BILLS),
                  "Formal S bill disagrees with sealed control")
        ticks = pair["boundary_ticks"]
        for r in (s,d):
            check(set(r) == set(BILLS) and type(r["correct"]) is bool and
                  r["decoder_F"] > 0 and r["encoder_F"] >= 0 and
                  r["F"] == r["decoder_F"]+r["encoder_F"] and 0 <= r["N"] <= r["decoder_Q"]
                  and r["decoder_Q"] > 0, "Decoder/encoder bill")
        check(ticks == sorted(set(ticks)) and all(0 < t < d["decoder_F"] for t in ticks) and
              d["encoder_F"] == pair["boundary_calls"] == len(ticks) and
              pair["boundary_Q"] == 32*len(ticks) and (ticks or s == d),
              "Boundary bill or unexposed pair mismatch")
        rows.append(dict(**pair["identity"],S=s,D=d,boundary_calls=len(ticks)))
    cohorts = {key:cohort(rs) for key,rs in
               (("all90",rows),("original30",rows[:30]),("new60",rows[30:]))}
    end = events[-1]
    check(end["protocol"] == protocol and end["cases"] == 90 and end["lane"] == lane,
          "Unexpected terminal record")
    full = cohorts["all90"]
    for arm in ("S","D"):
        check(all(full[arm][k] == end["summary"][arm][k] for k in BILLS)
              and isclose(full[arm]["macro_TPF"],end["summary"][arm+"_macro_TPF"]),
              "Worker/row aggregate disagrees")
    check(end["summary"]["boundary_calls"] == full["boundary_calls"]
          and end["summary"]["exposed_cases"] == full["exposed"], "Wrong exposure aggregate")
    return dict(schema="gemma-next-boundary-result-v1", protocol=protocol,
                deployment_protocol=registered_protocol, q=q, p=[1,4],
                samples_sha256=PANEL, scorer_sha256=SCORER, lane=lane, gpu=uuid,
                controls_sha256=controls, registration_sha256=sha256(reg_raw).hexdigest(),
                sources=reg["sources"], stream_sha256=sha256(stream).hexdigest(),
                exits=codes, cohorts=cohorts, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    reg = json.loads((args.run/"registration.json").read_bytes())
    control_name = Path(reg["controls"]["name"])
    check(control_name.name == str(control_name), "Unexpected control path")
    print(json.dumps(seal(args.run,args.run.parent/control_name),indent=2,allow_nan=False))
