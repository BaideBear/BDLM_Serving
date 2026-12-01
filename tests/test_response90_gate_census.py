import json

from tools.response90_gate_census import census


def test_direction_and_reference_only_are_counted_on_closed_paths(tmp_path):
    header = dict(kind="start", path="uniform", link_test=False, cap=512, prompt_rows=32)
    rows = [dict(kind="decision", state=dict(succ_openable=True, head=dict(start=32)),
                 gate=dict(den=3, context="full_reference", mother_fired=old, fired=new))
            for old, new in [(True, False), (True, True), (False, True), (False, True),
                             (False, False), (None, True)]]
    for i, closed in enumerate([True, False]):
        records = [dict(header, index=i), *rows]
        if closed:
            records.append(dict(kind="end", done=True, link_test=False))
        (tmp_path / f"{i:02d}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    c = census(tmp_path)["counts"]
    assert (c["paired_sparse"], c["measured_flips"], c["reference_only"]) == (5, 3, 1)
    assert (c["sparse_allow_full_deny"], c["sparse_deny_full_allow"]) == (1, 2)
    assert (c["both_allow"], c["both_deny"], c["paths_with_flips"], c["archived_paths"]) == (1, 1, 1, 1)
