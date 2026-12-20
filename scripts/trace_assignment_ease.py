"""Recheck the unique feasible Combined drawing across the two projection diagnostics."""

import argparse
from pathlib import Path

from assignment_motion import (
    SOURCE,
    as_trace,
    cohort,
    digest,
    initial,
    inputs,
    load_rows,
    mapping_of,
    read,
    reference,
    restore,
    save,
)
from score_stitch_program import checked

FILES = {
    "assignment_transfer": SOURCE,
    "assignment_motion": "eb857ed9a9a2ab0ec6583b25ad3615bd5933147c3973995c6132fb934bda0a39",
    "assignment_ease": "aa30a89e53e53698af5976947593ee28f8d2b81421e57dc3b67e95be399d1365",
}


def run(root, paired, refs, published):
    m, _ = inputs(root / "assignment_grade", "all", "grade_assignment_prior")
    if digest(refs) != m["refs"] or digest(paired / "paired.json") != m["paired"]:
        raise ValueError("Different references")
    (r,) = [
        v
        for v in load_rows(root)
        if v["unseen"] and v["results"][0]["scores"]["combined"]["feasible"]
    ]
    i = r["rank"]

    def source(folder, prefix):
        f = root / folder / f"{prefix}_{i:03d}_0_combined.json"
        receipt = f.parent / "all.json"
        if (
            digest(receipt) != FILES[folder]
            or digest(f) != read(receipt)["files"][f.name]
        ):
            raise ValueError("Archived case")
        return read(f)

    item = source("assignment_transfer", "solve")["item"]
    ref = cohort(paired, refs)[i - 1]
    _, tr, p = initial(item["drawing"], *reference(ref), None)
    g = mapping_of(p, ref, as_trace(tr))[2]
    rows = []
    for folder in ("assignment_motion", "assignment_ease"):
        solved = source(folder, "solve")["solutions"]["original"]
        metrics = source(folder, "score")["scores"]["original"]
        for name, v in metrics.items():
            if name == "previous" and len(rows) > 0:
                continue
            sol = item["solutions"]["original"] if name == "previous" else solved[name]
            q = restore(p, **sol["step"])
            report = checked(q, g)[0]
            failures = [
                e
                for e in report["items"]
                if e["status"] == "fail" and e["level"] == "T2"
            ]
            bad = [e["value"] for e in failures if e["check"] == "ease_ratio"]
            if bool(failures) == bool(v["t2"]):
                raise ValueError("T2 drift")
            rows.append(
                {
                    "method": name,
                    **{
                        k: v[k]
                        for k in (
                            "full_rule",
                            "self_pass",
                            "peak_um",
                            "panel_changed",
                            "lost",
                            "reassigned",
                            "f1_ppm",
                            "iou_ppm",
                            "stable_cut",
                            "t2",
                            "verified",
                            "joint",
                        )
                    },
                    "t2_failures": len(failures),
                    "ease_failures": len(bad),
                    "min_ratio": min(bad, default=""),
                    "max_ratio": max(bad, default=""),
                }
            )
    if len(rows) != 5:
        raise ValueError("Missing condition")
    save(root / "assignment_grade/all", {"easemotion_example.csv": rows}, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
