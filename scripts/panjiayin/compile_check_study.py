#!/usr/bin/env python3
"""A1: synthetic compiler and checker study; no external CAD import claim."""
import argparse, json, sys, time, traceback, hashlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from repair_study import build_garments, DEFAULT_CONFIG, copy_graph, provenance, write_csv
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.core.synth import inject_micro_segment, inject_spike, inject_seam_error
from sewable.compile import CompileProfile, compile_pattern, write_dxf, geom
from sewable.check import check_pattern, CheckConfig
from sewable.check.audit import reparse_dxf, compare_roundtrip
from sewable.check.t3_export import check_t3

LEVELS = ('T0','T1','T2','T2g','T3')
def flags(rep):
    out = {}
    for lv in LEVELS:
        its = rep.by_level(lv)
        out[lv+'_pass'] = rep.passed(lv)
        out[lv+'_fail'] = sum(x.status=='fail' for x in its)
        out[lv+'_warn'] = sum(x.status=='warn' for x in its)
        out[lv+'_evaluated'] = rep.evaluated(lv)
    out['spr'] = rep.spr()
    out['findings'] = json.dumps([{'level':i.level,'check':i.check,'status':i.status,'ids':i.ids} for i in rep.items if i.status in ('fail','warn')])
    return out

def clean_metrics(p,g,path,prof,compiled=None):
    cp = compiled if compiled is not None else compile_pattern(p,g,prof)
    write_dxf(cp,path)
    rd = reparse_dxf(path)
    audit = compare_roundtrip(p,cp,rd,tol_mm=0.5)
    rep = check_pattern(p,g)
    rep.items = [it for it in rep.items if it.level != 'T3']
    check_t3(p,rep,CheckConfig(),cp,str(path),None)
    r = flags(rep)
    r['audit_pass'] = all(i.status!='fail' for i in audit)
    r['piece_count_error'] = abs(len(rd['pieces'])-len(cp.pieces))
    r['audit_sew_max_mm'] = max((i.value for i in audit if i.check=='audit_sewline' and i.value is not None),default=0.)
    r['audit_notch_max_mm'] = max((i.value for i in audit if i.check=='audit_notches' and i.value is not None),default=0.)
    grains=[]; cuts=[]; spacings=[]; chords=[]; allowance_errors=[]; width_errors=[]
    plain=[]; ratio=[]
    for name,pc in cp.pieces.items():
        rp=rd['pieces'][pc.name]
        grains.append(float(np.max(np.linalg.norm(np.asarray(rp['grain'][0])-pc.grain.value,axis=1))))
        cuts.append(geom.hausdorff(np.asarray(rp['cut'][0]),pc.cutline.value))
        for poly in (pc.cutline.value,pc.sewline.value):
            spacings.extend(np.linalg.norm(np.roll(poly,-1,axis=0)-poly,axis=1).tolist())
        pan=p.panels[name]
        for ei,edge in enumerate(pan.edges):
            role=pc.roles[ei].value
            expected=pan.sa_mm[ei] if prof.use_pattern_sa and pan.sa_mm[ei] is not None else prof.allowance_mm[role]
            if role=='fold': expected=0.
            allowance_errors.append(abs(float(pc.allowance[ei].value)-expected))
            a=pc.sew_edge_start[ei]; b=pc.sew_edge_start[(ei+1)%len(pan.edges)]
            poly=pc.sewline.value
            seg=poly[a:b+1] if b>a else np.vstack((poly[a:],poly[:b+1]))
            pts=np.asarray([edge.point(float(t)) for t in np.linspace(0,1,1001)])
            chords.append(float(geom.point_polyline_distance(pts,seg,False).max()))
            for f in (0.3,0.5,0.7):
                P=geom.edge_point_at_fraction(edge,f)[0]
                width_errors.append(abs(float(geom.point_polyline_distance(P[None],pc.cutline.value)[0])-float(pc.allowance[ei].value)))
    for c in cp.graph.by_type('notch_pair'):
        rel=next(v for v in cp.graph.constraints if v.id==c.meta['relation'])
        st=p.stitches[c.meta['stitch']]
        a=c.args['s']; b=1-c.args['t'] if st.flip else c.args['t']
        if rel.type=='seam_equal': plain.append(abs(a*p.edge(c.args['a']).length()-b*p.edge(c.args['b']).length()))
        else: ratio.append(abs(a-b))
    r.update(grain_max_mm=max(grains,default=0.),cut_roundtrip_max_mm=max(cuts,default=0.),
             min_spacing_mm=min(spacings,default=0.),chord_sample_max_mm=max(chords,default=0.),
             allowance_profile_max_mm=max(allowance_errors,default=0.),allowance_distance_max_mm=max(width_errors,default=0.),
             plain_notch_arc_max_mm=max(plain,default=0.),ratio_notch_fraction_max=max(ratio,default=0.),
             n_plain_notch_pairs=len(plain),n_ratio_notch_pairs=len(ratio))
    r['chord_ok']=r['chord_sample_max_mm']<=0.1+1e-9
    r['spacing_ok']=r['min_spacing_mm']>=3.-1e-9
    r['profile_ok']=r['allowance_profile_max_mm']<1e-9
    return r,rep.to_json(),[i.to_dict() for i in audit]

def defects(p,g):
    # Split an unstitched straight edge and remap later graph edge references.
    used={tuple(ref) for s in p.stitches for ref in (s.a,s.b)}
    candidates=[(n,i) for n,pan in p.panels.items() for i,e in enumerate(pan.edges) if e.kind=='line' and (n,i) not in used and e.length()>3]
    if candidates:
        name,ei=candidates[0]
        q=inject_micro_segment(p,name,ei)
        data=g.to_json()
        def remap(v):
            if isinstance(v,list):
                if len(v)==2 and v[0]==name and isinstance(v[1],int): return [name,v[1]+(v[1]>ei)]
                return [remap(x) for x in v]
            if isinstance(v,dict): return {k:remap(x) for k,x in v.items()}
            return v
        yield 'micro_segment',q,ConstraintGraph.from_json(remap(data)),{'panel':name,'edge':ei,'length_mm':1.5}
    name=next(iter(p.panels))
    yield 'spike',inject_spike(p,name,0,300),copy_graph(g),{'panel':name,'vertex':0,'push_mm':300}
    yield 'seam_error',inject_seam_error(p,0,10),copy_graph(g),{'stitch':0,'delta_mm':10}
    gg=copy_graph(g); st=p.stitches[0]; rel=gg.seam_relation_for_stitch(st.a,st.b)
    gg.constraints=[c for c in gg.constraints if c.id!=rel.id]
    yield 'drop_relation',p.copy(),gg,{'removed_relation':rel.id}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--per-family',type=int,default=50)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    manifest=provenance(sys.argv);manifest['study']='A1 synthetic';manifest['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest['per_family']=a.per_family;manifest['threads']=1
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    cfg={**DEFAULT_CONFIG,'seed':0,'garments_per_family':a.per_family}
    garments=build_garments(cfg,out/'garments');(out/'dxf').mkdir()
    prof=CompileProfile.from_yaml(ROOT/'configs/compile_default.yaml')
    prof.creation_datetime='2026-11-19 00:00:00'
    rows=[];bad=[]
    with (out/'raw.jsonl').open('w') as raw:
        for k,meta in enumerate(garments):
            data=json.loads((out/'garments'/f"{meta['id']}.json").read_text());p=Pattern.from_json(data['pattern']);g=ConstraintGraph.from_json(data['graph'])
            row={'id':meta['id'],'family':meta['family']};t=time.perf_counter()
            try:
                r,rep,audit=clean_metrics(p,g,out/'dxf'/f"{meta['id']}.dxf",prof);row.update(r)
                raw.write(json.dumps({'id':meta['id'],'clean_report':rep,'audit':audit})+'\n')
            except Exception:
                row['error']=traceback.format_exc()
            row['runtime_s']=time.perf_counter()-t;rows.append(row)
            for kind,q,gg,inj in defects(p,g):
                br={'id':meta['id'],'family':meta['family'],'defect':kind,'injection':json.dumps(inj)}
                try:
                    rep=check_pattern(q,gg);br.update(flags(rep));raw.write(json.dumps({'id':meta['id'],'defect':kind,'report':rep.to_json()})+'\n')
                except Exception:br['error']=traceback.format_exc()
                bad.append(br)
            if (k+1)%10==0: print(f'{k+1}/{len(garments)} complete',flush=True)
    write_csv(out/'clean.csv',rows);write_csv(out/'defects.csv',bad)
    lines=['# A1 synthetic compile/check study','',f'Garments: {len(rows)}; execution errors: {sum(bool(r.get("error")) for r in rows)}.','', '| metric | pass / total |','|---|---|']
    for key in [lv+'_pass' for lv in LEVELS]+['audit_pass','chord_ok','spacing_ok','profile_ok']:
        lines.append(f'| {key} | {sum(bool(r.get(key)) for r in rows)}/{len(rows)} |')
    for key in ('audit_sew_max_mm','audit_notch_max_mm','grain_max_mm','cut_roundtrip_max_mm','chord_sample_max_mm','allowance_profile_max_mm','allowance_distance_max_mm','plain_notch_arc_max_mm','ratio_notch_fraction_max'):
        vals=[r[key] for r in rows if key in r];lines.append(f'\n{key}: max={max(vals) if vals else "NA"}')
    lines+=['','| defect | n | T0 fail | T1 fail | T1 warn | T2 fail |','|---|---|---|---|---|---|']
    for kind in sorted({r['defect'] for r in bad}):
        rr=[r for r in bad if r['defect']==kind];lines.append('| '+kind+' | '+str(len(rr))+' | '+' | '.join(str(sum(r.get(v,0)>0 for r in rr)) for v in ('T0_fail','T1_fail','T1_warn','T2_fail'))+' |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    (out/'README.md').write_text('''# A1 范围与指标\n200 件模式为相同 seed=0、每类50件的原修复实验生成器；小规模 per-family 仅作开发检查。没有仿真或商业 CAD 导入。\nT3 包含结构检查、编译器读回和独立 audit；audit_pass 单独报告。T0/T1/T2/T2g 以原始纸样为输入，T3以编译结果为输入。T4/T5 不在本实验范围。\n纹路线误差按独立解析的端点与编译结果对比；cut roundtrip 对比编译轮廓；sew audit 对比原曲线。piece_count_error 是数量差而非毫米误差。\n弦误差是每条原边1001个等参数采样点到对应编译折线的最大距离，是采样估计，不是连续曲线的严格上界。间距取缝线与裁剪线所有相邻顶点，包括转角；不豁免转角短边。\n缝份 profile 检查按角色/显式缝份值；allowance_distance 是每边0.3/0.5/0.7弧长位置到裁剪线的最近距离与宽度差，转角和临近边可影响它，作为诊断。\nplain刀口按匹配方向的弧长差（mm）；ease/gather按比例差（无量纲），并报告实际配对数。\n坏纸样每件每类注入一次。微小线段选择未缝合直边并同步重映射后续边引用；spike拉伸300 mm不保证每个几何都产生低于20度的尖角，必须查看实际检查结果。10 mm缝线扰动也未保证每种声明都越过其判定阈值。缺失关系组删除第一条缝的关系。\n告警和fail分开统计，不能将warn视为拦截。原始干净样本的fail是基线告警率，需分析是否确有几何缺陷，不能自动叫作误报；坏样本未fail也不能在未确认注入达到阈值时直接叫漏报。\nDXF、garments和raw.jsonl留在服务器；提交README、summary、CSV和manifest。\n''',encoding='utf-8')
    print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
