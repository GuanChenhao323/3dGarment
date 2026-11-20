"""Read-only evidence inventory for proposed shared-code changes."""
import ast,collections,csv,hashlib,json,sys,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
src=Path.home()/'sim_outputs/s1_full_1795103020/accepted';files=sorted(src.glob('*.json'));rows=[]
for p in files:
 d=json.loads(p.read_text())
 for c in d['graph']['constraints']:
  expr=c.get('args',{}).get('expr')
  if not expr:continue
  tree=ast.parse(expr,mode='eval');nodes=list(ast.walk(tree))
  def depth(n):return 1+max([depth(c) for c in ast.iter_child_nodes(n)],default=0)
  rows.append(dict(garment=d['id'],constraint=c['id'],chars=len(expr),nodes=len(nodes),depth=depth(tree),node_types=json.dumps(dict(collections.Counter(type(n).__name__ for n in nodes))),calls=json.dumps(sorted({ast.unparse(n.func) for n in nodes if isinstance(n,ast.Call)})),subscripts=sum(isinstance(n,ast.Subscript) for n in nodes)))
write_csv(out/'expressions.csv',rows)
m=provenance(sys.argv);assert not m['git_dirty'];m['input_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files};(out/'manifest.json').write_text(json.dumps(m,indent=2))
bad=[r for r in rows if r['chars']>500]
lines=['# Shared-code issue inventory','',f"{len(rows)} expressions in {len({r['garment'] for r in rows})} garments; {len(bad)} expressions >500 chars across {len({r['garment'] for r in bad})} garments.",f"Maximum chars={max(r['chars'] for r in rows)}, AST nodes={max(r['nodes'] for r in rows)}, depth={max(r['depth'] for r in rows)}; expressions with subscripts={sum(r['subscripts']>0 for r in rows)}.",'', 'These are expression inventory counts, not solver results. No shared-code changes or alternative evaluator executed.']
(out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Read-only inventory of actual harvested body expressions. Counts chars, AST size/depth and node classes without evaluating or rewriting them. Relate to body_edit_compat where 54 garments failed the 500-character check. Used to bound a proposed evaluator change for user review.\n');print('\n'.join(lines))
