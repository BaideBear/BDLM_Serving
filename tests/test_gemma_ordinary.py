from types import SimpleNamespace as NS

import pytest

from bdlm_serving.methods.t2t.budget_family import Law
from experiments.t2t.serving_slots.gemma_ordinary import project_sparse_head


def setup(accepted=(), resident=(), dirty=()):
    req = NS(origin=17, ordinal=2, tail=None, rebuild=False, ablation="00", head_first=False,
             reuse_paid_masks=False, prefix_order="right", law=Law(1, 4))
    rows = NS(accepted=set(accepted), initialized=set(resident), dirty=set(dirty))
    head = NS(ordinal=2, rows=rows, can_sample=True, sampler=NS(phase="sample"))
    return req, head, 529


def test_projection_receives_absolute_selected_addresses():
    req, head, base = setup(range(32), range(256), [1, 2, 3, 4])
    route, rows, sampled, prefix, cold = project_sparse_head(req, head, base, 32, lambda *args: args)
    assert route == "sparse" and len(rows) == len(sampled) == 32
    assert prefix == tuple(range(base+25, base+32))
    assert rows == tuple(base+j for j in [1, 2, 3, 4, *range(25, 53)])
    assert sampled == rows and not cold


def test_cold_rows_only_sampled_and_full_writeback_does_not_sample():
    req, head, base = setup([0], [0], [0])
    route, rows, sampled, prefix, cold = project_sparse_head(req, head, base, 32, lambda *a: a)
    assert rows == tuple(range(base, base+32)) and sampled == cold == rows[1:] and not prefix
    head.rows.dirty = head.rows.initialized = set(range(40))
    route, rows, sampled, prefix, cold = project_sparse_head(req, head, base, 32, lambda *a: a)
    assert route == "drain" and len(rows) == 32 and not (sampled or prefix or cold)


@pytest.mark.parametrize("field,value", [("tail", object()), ("rebuild", True), ("prefix_order", "oldest")])
def test_never_uses_head_only_projection_when_debt_may_be_parked(field, value):
    req, head, base = setup()
    setattr(req, field, value)
    with pytest.raises(ValueError):
        project_sparse_head(req, head, base, 64, lambda *a: pytest.fail("must not project"))
