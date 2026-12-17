"""Post hoc leave-one-informative-structure-out diagnostic for joint recovery."""

import argparse
from pathlib import Path

from analyze_program_exchange import METRICS, assignment, groups, stat, tail
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from exchange_programs import RUNS
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature


def sensitivity(rows):
    blocks = [a[:, :, :, METRICS.index("joint")].sum(2) for _, a in groups(rows)]
    live = [a for a in blocks if assignment(a) != assignment(a, True)]
    obs, mean, _, _, n = stat(blocks)
    a0, b0, _, _, _ = stat(live)
    if len(live) != n or obs - mean != a0 - b0 or n != 6:
        raise ValueError("Different informative groups")
    out = []
    for j in range(n + 1):
        remaining = live[:j] + live[j + 1 :]
        omitted = len(live[j]) if j < n else 0
        a, b, _, _, _ = stat(remaining)
        _, p = tail(remaining)
        group_delta = ((obs - mean) - (a - b)) / len(RUNS)
        delta = (a - b) / len(RUNS)
        out.append(
            {
                "omitted": omitted,
                "remaining": len(rows) - omitted,
                "group_micro": round(1000000 * group_delta),
                "delta_micro": round(1000000 * delta),
                "exact_ppm": round(1000000 * p),
            }
        )
    return sorted(out, key=lambda r: (-r["omitted"], r["group_micro"]))


def run(root, published):
    private(root)
    src = root / "exchange_grade"
    m, idx = inputs(src, "all", "grade_program_exchange")
    h = digest(src / "all/done.json")
    if h != "44dcfd1e3b764e24befd6f9d530163f5fc9a33238ab5bdfdd4bf5c3baec4ea76":
        raise ValueError("Changed grade")
    stamp = {
        "code": digest(Path(__file__)),
        "source": h,
        "helpers": {
            **m["helpers"],
            **signature(("analyze_program_exchange", "grade_program_exchange")),
        },
    }
    table = sensitivity([checked(src, idx, i) for i in range(1, 501)])
    out = root / "exchange_sensitivity"
    name = "exchange_sensitivity.csv"
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if (
            old != stamp
            or render(table) != (out / "all" / name).read_bytes()
            or render(table) != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Changed sensitivity")
        print("Verified group sensitivity")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    finish(out, "all", {}, {name: table})
    print(render(table).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
