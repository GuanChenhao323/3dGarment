import numpy as np
from sewable.solver import SolverConfig,solve,validate_manufacturable
from sewable.solver.engine import Problem
from sewable.solver.geometry_guard import geometry_rows,failures,guard_candidate
from sewable.solver.fixtures import bodice_case
from sewable.core.pattern import Pattern,Panel,Stitch
from sewable.solver.fixtures import _graph_from_stitches
from sewable.core.geometry import Line
from sewable.core.constraints import ConstraintGraph

def rectangle(width=30.,height=30.):
    v=np.array([[0,0],[width,0],[width,height],[0,height]],float)
    pan=Panel('p',v,[(0,1),(1,2),(2,3),(3,0)],[Line(v[i],v[(i+1)%4]) for i in range(4)])
    p=Pattern('p',{'p':pan},[Stitch(('p',0),('p',2),type='plain',intent_source='declared')])
    return p,_graph_from_stitches(p)

def test_legacy_default_and_valid_fixed_point():
    assert SolverConfig().geometry_mode=='legacy'
    p,g=rectangle();r=solve(p,g,SolverConfig(geometry_mode='repair'))
    assert validate_manufacturable(r,g)['manufacturable']
    assert p.to_json(precision=None)==r.pattern.to_json(precision=None)

def test_original_defect_is_included_and_repaired_when_possible():
    p,g=rectangle(30,12) # area 360; need about 1mm growth; geometry repair feasible
    cfg=SolverConfig(geometry_mode='repair');prob=Problem(p,g,cfg)
    assert any(r.label.startswith('area') and r.violation()>0 for r in geometry_rows(prob))
    r=solve(p,g,cfg)
    assert validate_manufacturable(r,g)['manufacturable'],r.summary()
    assert max(r.moved_mm.values())<=5

def test_guard_uses_cumulative_original_budget_and_new_defects():
    p,g=rectangle();prob=Problem(p,g,SolverConfig(geometry_mode='repair'));before=failures(prob.pattern)
    x=prob.x.copy();prob.set_x(x+10)
    assert guard_candidate(prob,before)==(False,'move_budget')

def test_frozen_invalid_geometry_stays_failure():
    p,g=rectangle(30,12);r=solve(p,g,SolverConfig(geometry_mode='repair',freeze=['p']))
    assert not validate_manufacturable(r,g)['manufacturable']
    np.testing.assert_array_equal(r.pattern.panels['p'].vertices,p.panels['p'].vertices)

def test_mirror_and_freezing_survive_opt_in():
    from sewable.solver.fixtures import mirror_case
    p,g=mirror_case();name=next(iter(p.panels));v=p.panels[name].vertices[0].copy()
    r=solve(p,g,SolverConfig(geometry_mode='repair',freeze=[(name,0)]))
    np.testing.assert_array_equal(r.pattern.panels[name].vertices[0],v)
    assert r.max_residual_mm<.1


def test_active_geometry_gradient_matches_free_variable_difference():
    v=np.array([[0,0],[100,0],[0,5]],float)
    pan=Panel('p',v,[(0,1),(1,2),(2,0)],[Line(v[i],v[(i+1)%3]) for i in range(3)])
    p=Pattern('p',{'p':pan},[]);prob=Problem(p,ConstraintGraph([]),SolverConfig(geometry_mode='repair'))
    x=prob.x.copy();active=[r for r in geometry_rows(prob) if r.violation()>0]
    assert any(r.label.startswith('angle') for r in active)
    for row in active:
        analytical=np.zeros(prob.vidx.n_free);prob.vidx.row_to_free(row.grads,analytical)
        numerical=np.zeros_like(analytical)
        for j in range(len(x)):
            h=1e-5;vals=[]
            for sign in [-1,1]:
                xx=x.copy();xx[j]+=sign*h;prob.set_x(xx)
                vals.append(next(r.value for r in geometry_rows(prob) if r.label==row.label))
            numerical[j]=(vals[1]-vals[0])/(2*h)
        prob.set_x(x)
        np.testing.assert_allclose(analytical,numerical,atol=1e-6,rtol=1e-4)


def test_fast_guard_matches_full_t1_failure_predicates():
    from sewable.check import check_pattern
    for width,height in [(30,30),(30,12),(.5,30),(-30,30)]:
        p,g=rectangle(width,height);rep=check_pattern(p,g)
        expected={(i.check,i.ids.get('panel'),i.ids.get('edge'),i.ids.get('vertex')) for i in rep.items if i.level=='T1' and i.status=='fail'}
        assert failures(p)==expected
