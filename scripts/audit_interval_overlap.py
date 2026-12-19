"""Count independent designs underlying repeated interval wins and regressions."""

import argparse
from pathlib import Path

from audit_forest_changes import summarize
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from repeat_typed_grade import ALL
from seam_fragments import signature

from sewable.gen.stitch_program import compact


def run(root, first, published):
    private(root)
    folder = root / "interval_verification"
    meta, idx = inputs(folder, "all", "grade_interval_programs")
    if meta["inputs"]["interval_grade"] != digest(
        root / "interval_grade/all/done.json"
    ):
        raise ValueError("Different predictions")
    out = root / "interval_overlap"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_forest_changes",
                    "grade_interval_programs",
                    "direct_gather_mode",
                    "repeat_typed_grade",
                )
            ),
            "origin": digest(folder / "all/done.json"),
        },
    )
    pairs = {}
    for i in PILOT if first else range(1, 501):
        r = checked(folder, idx, i)
        for k in (
            "original",
            "mode",
            "pair",
            "median",
            "role",
            "matched",
            "m_mode",
            "equal",
        ):
            for f in ("joint", "verified", "full_rule", "t1_fail", "ordered"):
                if f == "ordered" and k != "original":
                    continue
                delta = []
                for s in ALL:
                    if f == "ordered":
                        z = r["ordered"][s]
                        delta.append(int(z["joint"] == 4) - int(z[k] == 4))
                    else:
                        z = r["scores"][s]
                        delta.append(z["joint"][f] - z[k][f])
                pairs.setdefault((k, f), []).append(
                    (compact(r["group"]), r["unseen"], delta)
                )
    t = [dict(control=k, metric=f, **summarize(v)) for (k, f), v in pairs.items()]
    name = "intoverlap_counts.csv"
    part = "first" if first else "all"
    if not first:
        inputs(out, "first", Path(__file__).stem)
    if not published:
        finish(out, part, {}, {name: t})
    inputs(out, part, Path(__file__).stem)
    path = out / part / name
    if (
        path.read_bytes() != render(t)
        or published
        and path.read_bytes() != Path("reports", name).read_bytes()
    ):
        raise ValueError("Different report")
    print(name, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
