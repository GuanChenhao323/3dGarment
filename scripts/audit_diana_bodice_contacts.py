"""Independently check the fully closed top, welding only copies that already coincide in 3D."""
import argparse
from collections import Counter
import json
from pathlib import Path

from igl.copyleft.cgal import remesh_self_intersections
import numpy as np

from drape_diana_bodice import assemble
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def audit(root,folder):
    protocol=json.loads((folder/"protocol.json").read_text())
    assert protocol["closed_seams"]
    data=json.loads((root/"input.json").read_text())
    factory,pins,_,_=assemble(data,protocol["fine"])
    m=factory("source")
    nodes=build_constraints(m,XPBDConfig(),pins[protocol["support"]]).node
    faces=nodes[m.faces].astype(np.int64)
    assert (np.diff(np.sort(faces,axis=1),axis=1)>0).all()
    def inspect(x):
        np.testing.assert_allclose(x,x[nodes],rtol=0,atol=1e-4)
        _,_,pairs,_,_=remesh_self_intersections(np.array(x,dtype=float),faces,detect_only=True)
        kinds=Counter()
        for i,j in pairs:
            names=sorted(m.panel_names[k] for k in m.face_panel[[i,j]])
            kinds["/".join(names)]+=1
        return {"pairs":len(pairs),"by_panel":dict(kinds)}
    initial=inspect(m.x)
    results={}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as state:
            r=inspect(state["xyz"])
            results[path.stem]=dict(r,edge_crossings=int(state["crossings"]),settled=bool(state["settled"]))
    out={"initial":initial,"results":results}
    (folder/"contact_audit.json").write_text(json.dumps(out,indent=2))
    print(folder.parent.name,folder.name,"initial",initial["pairs"],"clear and settled",
          sum(not r["pairs"] and r["settled"] for r in results.values()),"/",len(results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("body_root",type=Path)
    p.add_argument("condition")
    a=p.parse_args()
    audit(a.body_root,a.body_root/a.condition)
