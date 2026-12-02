"""Check whether the same garment is preserved intact and repaired under both faults."""

import argparse
import csv
from pathlib import Path

VIEWS = ("released", "native_intact", "equalized", "excess")


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run(actions, radius, output):
    rows = records(actions)
    decisions = {(int(r["rank"]), r["receipt"], r["policy"]): r for r in rows}
    if len(decisions) != len(rows):
        raise ValueError("Repeated receipt decision")
    for r in records(radius):
        rank = int(r["rank"])
        view = r["receipt"]
        if r["policy"] == "three_mm":
            old = decisions[rank, view, "diagonal_gate"]
            if any(
                int(old[k]) != int(r[k]) for k in ("kept", "repair", "edit", "joint")
            ):
                raise ValueError("Changed point-estimate action")
        elif r["policy"] == "calibrated":
            key = (rank, view, "calibrated")
            if key in decisions:
                raise ValueError("Repeated interval decision")
            decisions[key] = r
    result = []
    for rank in sorted({k[0] for k in decisions}):
        keep = [decisions[rank, v, "keep"] for v in VIEWS]
        editable = all(int(r["joint"]) for r in keep[:2])
        faults = all(not int(r["repair"]) for r in keep[2:])
        for policy in (
            "keep",
            "equalize",
            "diagonal",
            "diagonal_gate",
            "calibrated",
            "supplied_gate",
            "best_keep_or_diagonal",
        ):
            if policy == "best_keep_or_diagonal":
                # Upper bound with privileged action choice; preserve intact identities.
                chosen = keep[:2] + [
                    max(
                        (decisions[rank, v, k] for k in ("keep", "diagonal")),
                        key=lambda r: (int(r["joint"]), int(r["repair"])),
                    )
                    for v in VIEWS[2:]
                ]
            else:
                chosen = [decisions[rank, v, policy] for v in VIEWS]
            intact = all(int(r["kept"]) for r in chosen[:2])
            damaged = all(int(r["repair"]) for r in chosen[2:])
            task = all(int(r["joint"]) for r in chosen)
            result.append(
                dict(
                    rank=rank,
                    policy=policy,
                    both_intact_editable=int(editable),
                    both_faults_material=int(faults),
                    keeps_both_intact=int(intact),
                    repairs_both_faults=int(damaged),
                    joint_on_both_faults=int(all(int(r["joint"]) for r in chosen[2:])),
                    identity_and_two_repairs=int(intact and damaged),
                    joint_on_all_four=int(task),
                    identity_and_all_tasks=int(intact and task),
                )
            )
    with output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("actions", "radius", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
