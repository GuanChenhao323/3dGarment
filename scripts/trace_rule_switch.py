"""Separate losing a repair from breaking a previously acceptable matched stitch."""

import argparse
from collections import Counter
from pathlib import Path

from audit_conditioned_use import BASE, TREAT, inspect, load_study
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import write

from sewable.gen.stitch_program import expand


def category(op, target):
    if op[0] == "seam_equal":
        return "unchanged"
    if op[0] != target[0]:
        return "type_error"
    if tuple(op[1]) != tuple(target[1]):
        return "side_error"
    return "correct_role"


def compare(trace, ops):
    lookup = {pair(*op[1:3]): op for op in ops}
    before, eq, learned = map(
        set, (trace["before"], trace[BASE]["bad"], trace[TREAT]["bad"])
    )
    events = []
    for i, t in enumerate(trace["oracle"]):
        key = pair(*t[1:3])
        label = "tie"
        if i in eq - learned:
            label = "new_repair" if i in before else "protected"
        if i in learned - eq:
            label = "lost_repair" if i in before else "new_damage"
        events.append((t[0], category(lookup[key], t), label))
    return events


def run(root, archive, out, first):
    cfg = read(archive / "protocol.json")
    if (
        cfg["code"] != digest(Path(__file__).with_name("audit_conditioned_use.py"))
        or cfg["first"] != first
        or any(
            digest(root / k / "protocol.json") != v for k, v in cfg["sources"].items()
        )
    ):
        raise ValueError("Wrong archive")
    old = read(archive / "details.json")
    src = load_study(root)
    cases = []
    for i, ((d, r, l), row) in enumerate(
        zip(src[:8] if first else src, old, strict=True), 1
    ):
        if row != inspect(root, i, d, r, l) or not row["comparable"]:
            raise ValueError("Changed comparison")
        trace = read(root / "old" / f"case_{i:03d}.json")["trace"]
        events = compare(trace, expand(d["geometry"], r[TREAT]))
        c = Counter(x[-1] for x in events)
        if (
            len(events) != row["matched"]
            or c["new_repair"] + c["protected"] != row["fixed_vs_equal"]
            or c["new_damage"] + c["lost_repair"] != row["harmed_vs_equal"]
        ):
            raise ValueError("Mismatched outcomes")
        cases.append({"rank": i, "unseen": row["unseen"], "events": events})
    table = []
    for s in ("total", "seen", "unseen"):
        group = [r for r in cases if s == "total" or r["unseen"] == int(s == "unseen")]
        for key in ("all", "seam_equal", "ease", "gather"):
            for role in (
                "all",
                "unchanged",
                "type_error",
                "side_error",
                "correct_role",
            ):
                c = Counter(
                    label
                    for r in group
                    for kind, action, label in r["events"]
                    if (key == "all" or kind == key)
                    and (role == "all" or action == role)
                )
                if c:
                    table.append(
                        {
                            "support": s,
                            "family": key,
                            "prediction": role,
                            "n": len(group),
                            "matched": sum(c.values()),
                            **{
                                k: c[k]
                                for k in (
                                    "new_repair",
                                    "protected",
                                    "lost_repair",
                                    "new_damage",
                                    "tie",
                                )
                            },
                        }
                    )
    out.mkdir(parents=True, exist_ok=False)
    record_json(
        out / "protocol.json",
        {"code": digest(Path(__file__)), "source": digest(archive / "details.json")},
    )
    record_json(out / "details.json", cases)
    write(out / "summary.csv", table)
    print("complete", len(cases), len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
