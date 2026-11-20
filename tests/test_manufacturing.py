import pytest
from sewable.solver import solve,accepted,validate_manufacturable
from sewable.solver.fixtures import bodice_case

def test_requires_actual_graph():
    p,g=bodice_case();r=solve(p,g)
    with pytest.raises(ValueError,match='graph'):validate_manufacturable(r)

def test_explicit_gate_keeps_legacy_acceptance_and_exposes_defects():
    p,g=bodice_case();r=solve(p,g);was=accepted(r)
    pan=next(iter(r.pattern.panels.values()));pan.vertices[:]=pan.vertices[0];pan.sync_edges()
    v=validate_manufacturable(r,g)
    assert accepted(r)==was
    assert not v['manufacturable']
    assert v['failures']

def test_graph_on_edit_result_takes_priority():
    p,g=bodice_case();r=solve(p,g);r.graph=g
    a=validate_manufacturable(r);b=validate_manufacturable(r,g)
    assert a==b
    assert a['hard_ok']
