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
