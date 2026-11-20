import copy
import json
import numpy as np
import pytest
from sewable.core.pattern import Pattern
from sewable.solver.edit import safe_eval, ExprError, prepare_edit
from sewable.solver.benchmark import make_edit_benchmark
from sewable.solver.fixtures import bodice_case

def test_lossless_vertices_controls_and_save(tmp_path):
    p=Pattern.from_json({'format':'gslm-lite','version':1,'units':'mm','name':'precision','panels':{'a':{'vertices':[[0.123456789012345,0.],[10.,0.],[0.,10.]],'edges':[{'type':'quadratic','endpoints':[0,1],'ctrl':[[5.123456789012345,-1.123456789012345]]},{'type':'line','endpoints':[1,2]},{'type':'line','endpoints':[2,0]}]}},'stitches':[]})
    q=Pattern.from_json(json.loads(json.dumps(p.to_json(precision=None))))
    np.testing.assert_array_equal(p.panels['a'].vertices,q.panels['a'].vertices)
    np.testing.assert_array_equal(p.panels['a'].edges[0].pts,q.panels['a'].edges[0].pts)
    rounded=p.to_json();assert rounded==p.to_json(precision=4)
    assert rounded['panels']['a']['vertices'][0][0]==0.1235
    p.save(tmp_path/'p.json',precision=None)
    np.testing.assert_array_equal(Pattern.load(tmp_path/'p.json').panels['a'].vertices,p.panels['a'].vertices)

def test_long_expression_and_static_design_keys():
    expr=' + '.join(['0.123456789012345']*40)
    assert len(expr)>500
    assert safe_eval(expr,{})==pytest.approx(40*.123456789012345)
    assert safe_eval('design["flare-skirt"]["rise"] + body["waist"]',{'design':{'flare-skirt':{'rise':.5}},'body':{'waist':80}})==80.5

def test_ast_limits_and_disallowed_dictionary_access():
    broad='1'
    for _ in range(9):broad=f'({broad}+{broad})'
    for expr in ['+'.join(['1']*70),broad,'1'*4097,'design[key]','other["x"]','body["waist"].real','design[__import__("os")]','1e309']:
        with pytest.raises(ExprError):safe_eval(expr,{'body':{'waist':80},'design':{},'other':{'x':1},'key':'waist'})

def test_body_metadata_fallback_and_design_values_do_not_mutate_inputs():
    p,g=bodice_case();g.meta.pop('measurements',None)
    p.meta['body']={'waist':80.,'wrist':18.};p.meta['design']={'hem':{'ease':{'v':2.5,'range':[0,4]}}}
    for c in g.by_type('dimension'):c.args['expr']='10 * (body.waist / 4 + design.hem.ease)'
    original_p=copy.deepcopy(p.meta);original_g=copy.deepcopy(g.to_json())
    tasks=make_edit_benchmark([(p,g)],n=5,seed=0);assert any(t['family']=='body' for t in tasks)
    pp,gg,_,_=prepare_edit(p,g,{'kind':'body','measurements':{'waist':96.}})
    assert all(c.args['value']==265. for c in gg.by_type('dimension'))
    assert gg.meta['measurements']['wrist']==18.
    assert p.meta==original_p and g.to_json()==original_g
    assert pp.meta['design']==original_p['design']
