"""Audit paired first-step feasibility and achieved edits on the frozen S370 cases."""

import argparse
from pathlib import Path

from experiments.structure import bounded_gather_direction as exp


def first_fail(r):
    return r["status"] == "linear" and not r["steps"]


def compare(rows, clean):
    group = "clean" if clean else "active"
    sub = [r for r in rows if r["reason"] == "active" and (not clean or r["initial"])]
    complete = [r["results"] for r in sub]
    base = [r["standard"] for r in complete]
    print(
        group,
        len(sub),
        "any_success",
        sum(any(a["pass"] for a in r.values()) for r in complete),
    )
    for arm in exp.ARMS:
        seq = [r[arm] for r in complete]
        pairs = list(zip(base, seq, strict=True))
        ok = [a for a in seq if a["pass"]]
        print(
            arm,
            {
                "first_infeasible_only_standard": sum(
                    first_fail(a) and not first_fail(b) for a, b in pairs
                ),
                "first_infeasible_only_arm": sum(
                    first_fail(b) and not first_fail(a) for a, b in pairs
                ),
                "rescued_from_first": sum(
                    first_fail(a) and b["pass"] for a, b in pairs
                ),
                "lost_at_first": sum(first_fail(b) and a["pass"] for a, b in pairs),
                "first_pass": sum(len(a["steps"]) == 1 for a in ok),
                "max_receiver_um": max((a["receiver_um"] for a in ok), default=0),
                "accepted_old_cut": sum(
                    a["status"] == "accepted" and not a["pass"] for a in seq
                ),
            },
        )


def main(root, receipt):
    exp.store.old.private(root)
    folder = root / exp.STUDY
    files = exp.store.old.bind(folder, receipt)
    exp.store.old.base.check(folder, "all")
    tag = exp.read(folder / "protocol.json")
    if (
        tag["code"] != exp.digest(Path(exp.__file__))
        or tag["spec"] != exp.digest(exp.SPEC)
        or tag["archives"] != exp.ARCHIVES
    ):
        raise ValueError("Study mismatch")
    parents = {k: exp.store.old.bind(root / k, h) for k, h in exp.ARCHIVES.items()}
    rows = []
    for i in range(1, 501):
        r = exp.store.old.checked(folder, files, i)
        if r["input"] != {k: v[f"case_{i:03d}.json"] for k, v in parents.items()}:
            raise ValueError("Parent mismatch")
        if r["reason"] == "active":
            if abs(abs(r["before"] - r["after"]) * r["receiver"] - 25) > 1e-6:
                raise ValueError("Unexpected edit size")
            if not 1.1 <= r["after"] <= 3:
                raise ValueError("Unexpected ratio")
        rows.append(r)
    exp.store.prior.model.save(folder, "all", rows, True, exp.tables(rows))
    for clean in (False, True):
        compare(rows, clean)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("receipt")
    main(**vars(parser.parse_args()))
