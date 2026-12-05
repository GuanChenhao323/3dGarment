"""Audit when a published cut can accept the registered native edit displacement."""

import argparse
from collections import Counter
from pathlib import Path

from audit_published_sleeve_substitutions import NAMES
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_mixed_missing_gathers import prepare_actions
from test_paired_release_grading import same_panel
from test_published_single_gather_edits import atomic_table
from test_source_relative_sleeve_substitution import relative

from sewable.core.pattern import load_garmentcode


def incident(p):
    return Counter(
        tuple(sorted((s.a, s.b)))
        for s in p.stitches
        if s.a[0] in NAMES or s.b[0] in NAMES
    )


def audit(a):
    plan = a.cohort / "protocol.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(plan),
            "code": digest(Path(__file__)),
            "scope": "compare existing native panels, edge types, and incident stitch addresses; no reindexing",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] != "11":
            continue
        act = prepare_actions(a.data, item)
        now = act.draft(act.declared)
        after = act.draft(act.future(act.declared))
        src, base, end = map(load_garmentcode, (act.source, now, after))
        for stage, x, y in (
            ("release_redraft", src, base),
            ("native_edit", base, end),
            ("release_edit", src, end),
        ):
            xs, ys = incident(x), incident(y)
            changed = [
                name
                for name in sorted(x.panels.keys() & y.panels.keys())
                if not same_panel(x.panels[name], y.panels[name])
            ]
            rows.append(
                {
                    "rank": rank,
                    "comparison": stage,
                    "only_first_panels": len(x.panels.keys() - y.panels.keys()),
                    "only_second_panels": len(y.panels.keys() - x.panels.keys()),
                    "changed_panel_topology": len(changed),
                    "changed_sleeve_topology": "|".join(
                        n for n in changed if n in NAMES
                    ),
                    "lost_sleeve_stitch_addresses": sum((xs - ys).values()),
                    "new_sleeve_stitch_addresses": sum((ys - xs).values()),
                    "source_sleeve_arcs": sum(
                        e.kind == "arc"
                        for n in NAMES
                        if n in x.panels
                        for e in x.panels[n].edges
                    ),
                    "release_edit_available": int(act.target is not None),
                    "native_relative_edit_available": int(
                        relative(now, now, after) is not None
                    ),
                }
            )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        p.add_argument(k, type=Path)
    audit(p.parse_args())
