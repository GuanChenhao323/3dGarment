"""Compare four predicted views and acquire one depth patch in the most separated view."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save


def run(root, out):
    groups = [root / str(yaw) for yaw in (0,90,180,270)]
    regs = [read(folder/"protocol.json") for folder in groups]
    for reg, path in zip(regs,groups):
        if reg["yaw"] != int(path.name) or any(v != regs[0][k] for k,v in reg.items() if k != "yaw"):
            raise ValueError("Views are not from the same registered study")
    cases, rows = [], []
    for gid in regs[0]["ids"]:
        name = gid.split("__")[-1]+".json"
        candidates = [read(path/name) for path in groups]
        gaps = [c["sites"]["interval"]["ref_gap_mm"] if c["sites"] else None for c in candidates]
        available = [i for i,g in enumerate(gaps) if g is not None]
        idx = max(available,key=lambda i:gaps[i]) if available else 0
        cases.append({"id":gid,"yaw":regs[idx]["yaw"] if available else None,"gaps_mm":gaps})
        rows.extend(r["interval"] for r in candidates[idx]["rows"])
    save(out,{"registrations":[digest(path/"protocol.json") for path in groups],"source":digest(Path(__file__)),
              "cases":cases,"joint":{k:sum(r[k] for r in rows) for k in rows[0]}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    run(a.views,a.out)
