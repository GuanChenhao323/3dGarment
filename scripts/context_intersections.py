"""Cross-tabulate verification, correct instructions and self-compliance."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from seam_fragments import signature

SOURCE = "b766333b94bac6e92e592eca648b61597477af0d529effab16fd0fd284b29107"
FIELDS = ("verified", "full_rule", "self_pass")
OUT = "context_intersections.csv"


def state(score):
    flags = tuple(score[t] for t in FIELDS)
    if not all(v in (0, 1) for v in flags) or score["joint"] != int(all(flags)):
        raise ValueError("Invalid outcome")
    return tuple(map(int, flags))


def tabulate(rows):
    table = []
    for arm in ("frequency", "plan"):
        counts = Counter((state(s["position"]), state(s[arm])) for s in rows)
        for (before, after), n in sorted(counts.items()):
            table.append(
                dict(
                    method=arm,
                    **{"old_" + k: x for k, x in zip(FIELDS, before, strict=True)},
                    **{"new_" + k: x for k, x in zip(FIELDS, after, strict=True)},
                    n=n,
                )
            )
    return table


def verify(table):
    with Path("reports/context_execution_pairs.csv").open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    for arm in ("frequency", "plan"):
        bins = [r for r in table if r["method"] == arm]
        if sum(r["n"] for r in bins) != 500:
            raise ValueError("Wrong denominator")
        for k in (*FIELDS, "joint"):

            def outcome(r, side, key=k):
                if key == "joint":
                    return int(all(r[side + t] for t in FIELDS))
                return r[side + key]

            (prior,) = [
                r
                for r in rows
                if r["method"] == arm
                and r["control"] == "position"
                and r["metric"] == k
            ]
            for name, diff in (("higher", 1), ("lower", -1)):
                if sum(
                    r["n"]
                    for r in bins
                    if outcome(r, "new_") - outcome(r, "old_") == diff
                ) != int(prior[name]):
                    raise ValueError("Changed pairs")


def run(root, published):
    private(root)
    source = root / "context_execution"
    if digest(source / "all/done.json") != SOURCE:
        raise ValueError("Wrong study")
    _, files = inputs(source, "all", "verify_context_kernel")
    pilot = {i: checked(source, files, i)["scores"] for i in PILOT}
    tabulate(pilot.values())
    rows = [checked(source, files, i)["scores"] for i in range(1, 501)]
    if any(rows[i - 1] != s for i, s in pilot.items()):
        raise ValueError("Pilot mismatch")
    table = tabulate(rows)
    verify(table)
    out = root / "context_intersections"
    stamp = {
        "code": digest(Path(__file__)),
        "source": SOURCE,
        "pairs": digest(Path("reports/context_execution_pairs.csv")),
        "helpers": signature(
            (
                "check_plan_evidence",
                "draw_port_stream",
                "plan_conditional_links",
                "compare_vertex_transfer",
                "direct_gather_mode",
            )
        ),
    }
    if published:
        meta, _ = inputs(out, "all", Path(__file__).stem)
        if stamp != meta or any(
            render(table) != p.read_bytes()
            for p in (out / "all" / OUT, Path("reports") / OUT)
        ):
            raise ValueError("Changed table")
        print("Verified outcome intersections")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    finish(out, "all", {}, {OUT: table})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
