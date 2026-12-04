"""Compare the exact same four executable repairs under partial material-area observations."""

import argparse
from collections import defaultdict
from pathlib import Path

from summarize_sleeve_material_repair import read, save


def run(a):
    panels = tuple(
        f"{side}_sleeve_{half}" for side in ("left", "right") for half in ("f", "b")
    )
    subsets = {
        "all_four": panels,
        "both_front": panels[::2],
        "both_back": panels[1::2],
        "left_only": panels[:2],
        "right_only": panels[2:],
    }
    subsets.update({p: (p,) for p in panels})
    valid = {r["rank"] for r in read(a.contacts) if r["valid"] == "1"}
    original = {(r["rank"], r["damaged_side"], r["method"]): r for r in read(a.grades)}
    bank = {(r["rank"], r["damage"], r["mask"]): r for r in read(a.bank)}
    groups = defaultdict(dict)
    for row in read(a.candidates):
        groups[row["rank"], row["damage"], row["observation"]][row["mask"]] = row
    buckets = defaultdict(list)
    for (n, s, obs), rows in groups.items():
        if set(rows) != {"00", "01", "10", "11"}:
            raise ValueError("Missing candidate")
        for prior, masks in (("free", tuple(rows)), ("one", ("10", "01"))):
            ref = original[n, s, "material_" + obs + "_" + prior]
            for name, selected_panels in subsets.items():
                costs = {
                    m: max(float(rows[m][p]) for p in selected_panels) for m in masks
                }
                first, second = sorted(masks, key=costs.get)[:2]
                choice = first if costs[second] - costs[first] > 1e-12 else ""
                if name == "all_four" and ref["selected"] != choice:
                    raise ValueError("All-panel result changed")
                correct = choice == ref["source"]
                joint = int(bank[n, s, choice]["joint"]) if choice else 0
                for scope in ("all", "collision_free") if n in valid else ("all",):
                    buckets[scope, obs, prior, name].append(
                        (n, correct, joint, not choice)
                    )
    out = []
    for (scope, obs, prior, name), entries in sorted(buckets.items()):
        designs = defaultdict(list)
        for n, _, joint, _ in entries:
            designs[n].append(joint)
        if any(len(x) != 2 for x in designs.values()):
            raise ValueError("Missing orientation")
        out.append(
            {
                "cohort": scope,
                "observation": obs,
                "prior": prior,
                "panels": name,
                "designs": len(designs),
                "receipts": len(entries),
                "correct": sum(x[1] for x in entries),
                "joint": sum(x[2] for x in entries),
                "abstained": sum(x[3] for x in entries),
                "both_orientations": sum(all(p) for p in designs.values()),
            }
        )
    save(a.output, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("candidates", "grades", "bank", "contacts", "output"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
