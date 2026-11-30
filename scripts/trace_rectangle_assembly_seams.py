"""Match declared seam residuals on the received drawing with native sewn seam distances."""

import argparse
import csv
import json
from pathlib import Path

from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from project_marked_rectangle import project_panels
from repair_rectangular_panels import residual
from test_seams_after_coordinate_repair import assess, manifests
from sewable.gen.schema import text_to_pattern


def main(root, study, out):
    prot = json.loads((study / "protocol.json").read_text())
    wanted = {rank: (rid, keys) for rank, rid, keys in prot["cases"]}
    ids, preds, paths = manifests(root, None, "broad")
    rows = []
    with paths[0].open() as clean, paths[1].open() as received:
        for rank, (rid, pred) in enumerate(zip(ids, preds, strict=True), 1):
            cr, dr = json.loads(next(clean)), json.loads(next(received))
            if rank not in wanted:
                continue
            if not rid == cr["id"] == dr["id"] == wanted[rank][0]:
                raise ValueError("Assembly roster changed")
            x = json.loads((study / f"case_{rank}.json").read_text())
            keys = {pair(*v) for v in wanted[rank][1]}
            if keys != {pair(*v) for v in x["stitches"].values()}:
                raise ValueError("Trace keys changed")
            declared = relations(cr["messages"][-1]["content"][0]["text"])
            source = text_to_pattern("{}", geometry_text=cr["geometry_text"])[0]
            raw = text_to_pattern("{}", geometry_text=dr["geometry_text"])[0]
            single, four = {}, {}
            assess(cr, dr, pred, collect=single)
            assess(cr, dr, pred, editor=project_panels, collect=four)
            variants = {
                "raw": raw,
                "mid": four["stop"],
                "single": single["v2"],
                "four": four["v2"],
                "equal": four["equal"],
                "shape": four["shape"],
                "declared": four["declared"],
            }
            for index, (sid, k) in enumerate(
                sorted(x["stitches"].items(), key=lambda a: int(a[0])), 1
            ):
                matches = declared.get(pair(*k), [])
                op = matches[0] if len(matches) == 1 else None
                for arm, pat in variants.items():
                    m = x["results"][arm]
                    rows.append(
                        dict(
                            position=rank,
                            join=index,
                            arm=arm,
                            declared_type=op[0] if op else "unscored",
                            source_residual_mm=residual(source, op) if op else "",
                            achieved_residual_mm=residual(pat, op) if op else "",
                            assembly_ok=int("failure" not in m),
                            curve_distance_mm=m["curves"].get(sid, ""),
                        )
                    )
            if rank == max(wanted):
                break
    if len(rows) != sum(len(keys) for _, keys in wanted.values()) * len(variants):
        raise ValueError("Missing an arm or registered join")
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "study", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    main(a.root, a.study, a.output)
