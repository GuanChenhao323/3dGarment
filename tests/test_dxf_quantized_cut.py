import numpy as np
import pytest
from sewable.compile.dxf import _W
from sewable.check.t3_export import structural_items
from sewable.check.config import CheckConfig

def vertices(writer):
    pairs=list(zip(writer.lines[::2],writer.lines[1::2]));out=[];current=None
    for code,value in pairs:
        code=int(code)
        if code==0:
            if current is not None:out.append(current)
            current={} if value=='VERTEX' else None
        elif current is not None and code in (10,20):current[code]=float(value)
    return [(v[10],v[20]) for v in out]

@pytest.mark.parametrize('nd,scale,epsilon',[(2,1.,.004),(4,1/25.4,.001)])
def test_quantized_closed_cut_deduplicates_without_moving_written_points(nd,scale,epsilon):
    pts=np.array([[epsilon,0.],[-epsilon,0.],[10.,0.],[0.,10.],[epsilon/2,0.]])
    original=pts.copy();w=_W(nd,scale);w.polyline('1',pts,True)
    assert vertices(w)==[(0.,0.),(float(w.num(10.)),0.),(0.,float(w.num(10.)))]
    np.testing.assert_array_equal(pts,original)

@pytest.mark.parametrize('layer,closed',[('14',True),('1',False)])
def test_other_polylines_unchanged(layer,closed):
    w=_W(2,1.);pts=np.array([[0.,0.],[.004,0.],[10.,0.],[0.,10.]])
    w.polyline(layer,pts,closed);assert len(vertices(w))==4

def test_degenerate_cut_raises_before_writing_entity():
    w=_W(2,1.)
    with pytest.raises(ValueError,match='three distinct'):w.polyline('1',np.array([[0.,0.],[.001,0.],[10.,0.]]),True)
    assert not w.lines

@pytest.mark.parametrize('length,duplicates',[(.01,0),(.009999999999999787,0),(.009999,1),(0.,1)])
def test_t3_boundary_tolerance_does_not_hide_short_edges(length,duplicates):
    poly=np.array([[0.,0.],[length,0.],[10.,0.],[10.,10.],[0.,10.]])
    d={'style_text':{'Units':'METRIC'},'blocks':{'p':{'polylines':[{'layer':'1','closed':True,'pts':poly}],'points':[],'lines':[]}}}
    check=next(x for x in structural_items(d,'',CheckConfig()) if x.check=='cut_geometry')
    assert check.ids['duplicates']==duplicates
