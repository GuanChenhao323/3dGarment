"""Summarize repeated-camera and leave-one-perturbation-out Diana retrieval."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(root):
    groups = defaultdict(list)
    for body in ("0.96-narrowArm", "1.04-deepChest"):
        repeat = json.loads((root / body / "visible_edits.json").read_text())
        patches = json.loads((root / body / "visible_edit_patches.json").read_text())
        for epoch in ("xyz", "late_xyz"):
            views = ("front", "side")
            # Select one camera per fold using raw native-reference separation alone.
            quality = {}
            for view in views:
                for row in patches[f"{view}_{epoch}"]:
                    if row["rule"] == "interval" and row["quantum"] == 0:
                        quality[row["seed"], view] = row["reference_score"]
            for view in views:
                key = f"{view}_{epoch}"
                for r in repeat[key]:
                    group = body, epoch, view, "one_reference_seed", r["metric"], r["method"]
                    groups[group].append((True, r["margin"] > 0, r["worst_margin"] > 0, None))
                for r in patches[key]:
                    best = max(views, key=lambda v: quality[r["seed"], v])
                    for label in ([view, "reference_selected"] if best == view else [view]):
                        group = body, epoch, label, r["rule"], f'depth_{r["quantum"]}mm', r["query"]
                        groups[group].append((r["available"], r["hit"], r["stable"], r.get("inside")))
    for key, rows in sorted(groups.items()):
        count = len(rows)
        expected = 12 if key[3] == "one_reference_seed" else 6
        if count != expected:
            raise ValueError(f"{key} returned {count} of {expected} comparisons")
        available, hits, stable, inside = zip(*rows)
        yield (*key, count, sum(available), sum(hits), sum(stable),
               "" if inside[0] is None else sum(inside))


def write(root, out):
    w = csv.writer(out, lineterminator="\n")
    w.writerow(("body", "epoch", "view", "rule", "metric", "query", "n", "available",
                "hits", "hits_all_five_offsets", "inside_own_reference_band"))
    w.writerows(summarize(root))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    write(p.parse_args().root, sys.stdout)
