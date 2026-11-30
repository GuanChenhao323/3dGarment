"""Compare complete sleeves across grid spacings at corresponding axial and paper-x positions."""
import argparse
import json
from pathlib import Path

import numpy as np

from drape_diana_bodice import assemble


def aligned_sleeve(x, rest, coarse_rest, level):
    width, height = 32*level+1, 24*level+1
    shape = (2,height,width)
    src = rest[-2*width*height:].reshape(*shape,2)
    values = x[-2*width*height:].reshape(*shape,3)
    out = np.zeros((2,25,33,3))
    max_paper_error = 0.
    for side in range(2):
        for j in range(25):
            curve = src[side,j*level]
            positions = values[side,j*level]
            if curve[-1,0] < curve[0,0]:
                curve,positions = curve[::-1],positions[::-1]
            source_x = curve[:,0]
            target = coarse_rest[side,j]
            target_x = target[:,0]
            if not np.all(np.diff(source_x)>0) or target_x.min()<source_x.min()-1e-6 or target_x.max()>source_x.max()+1e-6:
                raise ValueError("cross-grid paper coordinates do not bracket coarse samples")
            y = np.interp(target_x,source_x,curve[:,1])
            max_paper_error = max(max_paper_error,float(np.max(np.abs(y-target[:,1]))))
            for k in range(3):
                out[side,j,:,k] = np.interp(target_x,source_x,positions[:,k])
    return out[:,:,:-1],max_paper_error


def compare(root):
    data = json.loads((root/"input.json").read_text())
    factory = {g:assemble(data,g)[0] for g in (1,2)}
    result = {}
    for key in ("xyz","late_xyz"):
        fields,states = {},{}
        for name in ("targetA","targetB"):
            ref = factory[1](name).rest_2d[-2*25*33:].reshape(2,25,33,2)
            for grid in (1,2):
                with np.load(root/f"ccd_grid{grid}_{name}.npz") as record:
                    row = json.loads(str(record["row"]))
                    matched,err = aligned_sleeve(record[key],factory[grid](name).rest_2d,ref,grid)
                states[f"{name}-{grid}"] = dict(outcome=row["outcome"],pairs=row["final_pairs"],
                                                cuff_y=float(matched[:,-1,:,1].mean()),paper_alignment_mm=err)
                fields[name,grid] = matched
        gap = [fields["targetA",g]-fields["targetB",g] for g in (1,2)]
        result[key] = dict(states=states,cuff_A_minus_B=[float(d[:,-1,:,1].mean()) for d in gap],
                           mean_grid_shift_mm={n:float(np.linalg.norm(fields[n,2]-fields[n,1],axis=-1).mean())
                                               for n in ("targetA","targetB")},
                           mean_edit_response_change_mm=float(np.linalg.norm(gap[0]-gap[1],axis=-1).mean()))
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(compare(p.parse_args().root),indent=2))
