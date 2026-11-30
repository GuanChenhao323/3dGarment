"""Compare unavoidable and realized edge strain at each welded sleeve-to-armhole segment."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

from drape_diana_bodice import assemble
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def cap_segments(mesh, caps, pins):
    node = build_constraints(mesh, XPBDConfig(), pins).node
    chart_edges = defaultdict(list)
    for a,b in mesh.edges():
        key = tuple(sorted((node[a],node[b])))
        chart_edges[key].append((int(mesh.vertex_panel[a]), np.linalg.norm(mesh.rest_2d[a]-mesh.rest_2d[b])))
    segments = []
    for side,cap in enumerate(caps):
        for j,(a,b) in enumerate(zip(cap,np.roll(cap,-1))):
            copies = chart_edges[tuple(sorted((node[a],node[b])))]
            body, = [length for panel,length in copies if panel < 2]
            sleeve, = [length for panel,length in copies if panel == 2 + side]
            segments.append((side,j,a,b,body,sleeve))
    return segments


def audit(root):
    factory,pins,caps,_ = assemble(json.loads((root/"input.json").read_text()),1)
    for path in sorted((root/"free-ccd-local").glob("*.npz")):
        name,seed = path.stem.rsplit("-",1)
        segments = cap_segments(factory(name),caps,pins["free"])
        with np.load(path) as data:
            for key in ("xyz","late_xyz"):
                x = data[key]
                for side,j,a,b,body,sleeve in segments:
                    actual = np.linalg.norm(x[a]-x[b])
                    bound = abs(body-sleeve)/(body+sleeve)
                    observed = max(abs(actual/body-1),abs(actual/sleeve-1))
                    if observed + 1e-10 < bound:
                        raise AssertionError("welded edge violates its metric lower bound")
                    yield dict(body=root.name,design=name,seed=seed,endpoint=key,side=side,segment=j,
                               torso_mm=body,sleeve_mm=sleeve,assembled_mm=actual,
                               bound=bound,observed=observed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    rows = list(audit(p.parse_args().root))
    if rows:
        w = csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
