import numpy as np
import pytest
from sewable.core.geometry import CubicBezier,QuadBezier,Arc
from sewable.compile.profile import CompileProfile
from sewable.compile.quality import edge_polyline,distances,rounding_bound,flatten_bounded,QualityConflict
from sewable.compile.geom import point_polyline_distance

@pytest.mark.parametrize('edge',[QuadBezier([0,0],[2,40],[40,0]),CubicBezier([0,0],[100,0],[-100,0],[1,0]),CubicBezier([0,0],[5,40],[35,-40],[40,0]),Arc([0,0],[40,0],25,False,'left')])
@pytest.mark.parametrize('units',['METRIC','ENGLISH'])
def test_chord_budget_including_output_rounding(edge,units):
    p=CompileProfile(quality_mode='chord',units=units);poly=edge_polyline(edge,p)
    samples=np.array([edge.point(t) for t in np.linspace(0,1,10001)])
    assert point_polyline_distance(samples,poly,False).max()+rounding_bound(p)<=.1+1e-9
    np.testing.assert_array_equal(poly[[0,-1]],np.array([edge.start,edge.end]))

def test_depth_limit_is_not_silent():
    with pytest.raises(QualityConflict,match='depth_limit'):flatten_bounded(QuadBezier([0,0],[0,100],[100,0]),.001,max_depth=0)

def test_legacy_is_default():
    assert CompileProfile().quality_mode=='legacy'

from sewable.core.geometry import Line
from sewable.compile.quality import simplify_open,cut_polyline,written

def test_fixed_short_edge_reports_conflict():
    with pytest.raises(QualityConflict,match='spacing_conflict'):
        edge_polyline(Line([0,0],[2,0]),CompileProfile(quality_mode='strict'))

def test_quantized_spacing_cannot_round_below_three():
    p=CompileProfile(quality_mode='strict')
    # Input distance >3, rounded distance <3.
    pts=np.array([[0.,0.],[2.124,2.124]])
    assert np.linalg.norm(pts[1]-pts[0])>3
    assert np.linalg.norm(written(pts,p)[1]-written(pts,p)[0])<3
    with pytest.raises(QualityConflict):simplify_open(pts,.09,3,p)

def test_generated_corner_point_can_go_but_design_anchors_stay():
    p=CompileProfile(quality_mode='strict')
    q=np.array([[0,0],[.004,0],[10,0],[10,10],[0,10]],float)
    out,tags=cut_polyline(q,np.array([3,1,3,3,3]),p)
    np.testing.assert_array_equal(out,q[[0,2,3,4]])
    assert np.min(np.linalg.norm(np.roll(written(out,p),-1,axis=0)-written(out,p),axis=1))>=3

def test_anchored_short_closed_interval_reports_conflict():
    p=CompileProfile(quality_mode='strict')
    with pytest.raises(QualityConflict):cut_polyline(np.array([[0,0],[2,0],[10,10],[0,10]],float),np.array([3,3,3,3]),p)
