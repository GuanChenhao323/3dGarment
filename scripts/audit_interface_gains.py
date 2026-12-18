"""Check how the independent geometry assignment loses recovered graph cases."""

import argparse
import json
from pathlib import Path

from audit_edge_assignment import classify
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from edge_assignment_gap import inspect
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SOURCES = {
    "swap_transfer": "grade_interface_drawings",
    "swap_checked": "grade_interface_swaps",
    "swap_draw": "draw_interface_plans",
    "draw": "draw_conditional_links",
}
TRANSFER = "18eef2325a77d7403d068a1810a2efd9b4756ab1ceb69cd592aef6842e87a5c9"


def diagnose(i, src, root, ref):
    name = f"case_{i:03d}.json"
    sig = {k: f[name] for k, (_, f) in src.items()}
    t, g, a, b = [checked(root / k, f, i) for k, (_, f) in src.items()]
    if any(t["input"][k] != sig[k] for k in ("draw", "swap_draw", "swap_checked")):
        raise ValueError("Changed drawing")
    z = t["scores"]["vertical"]
    topo = g["scores"]["vertical"]
    tags = []
    if topo["incidence"]:
        if not g["scores"]["replay"]["incidence"]:
            tags.append("gain")
        if "novel" in g["tags"]:
            tags.append("novel_hit")
    record = {"rank": i, "input": sig, "tags": tags}
    if not tags:
        return record
    witness = None
    if not z["complete"]:
        owner = a["owners"]["vertical"]
        item = (
            b["drawings"][b["owners"]["joint"]]
            if owner == "mixed"
            else a["entries"][owner]
        )
        d = item["entries"]["separate"]["drawing"]["geometry"]
        p = parse_output(compact(d), "geometry")[0]
        witness = json.loads(compact(inspect(p, reference(ref)[0])))
    return {
        **record,
        "reason": classify(z, witness),
        "witness": witness,
        "oriented": topo["oriented"],
        "exact": topo["exact"],
        "verified": z["verified"],
        "joint": z["joint"],
    }


def tables(rows):
    data = []
    for tag, n in (("gain", 30), ("novel_hit", 6)):
        g = [r for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Cohort changed")
        for reason in ("complete", "panel", "edge", "tied", "limited"):
            subset = [r for r in g if r["reason"] == reason]
            data.append(
                {
                    "subset": tag,
                    "reason": reason,
                    "n": len(subset),
                    **{
                        m: sum(r[m] for r in subset)
                        for m in ("oriented", "exact", "verified", "joint")
                    },
                }
            )
    return {"swap_assignment.csv": data}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    p = src["swap_transfer"][0]
    if not (
        hashes["swap_transfer"] == TRANSFER
        and all(
            hashes[k] == p["sources"][k] for k in ("swap_checked", "swap_draw", "draw")
        )
        and digest(refs) == src["swap_checked"][0]["refs"]
        and digest(paired / "paired.json")
        == "2b394dcef6fea59872b62f3a9c6fbd92024c651aced4e9a7859a18d65538020f"
    ):
        raise ValueError("Stale record")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **p["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "audit_edge_assignment",
                    "edge_assignment_gap",
                    "match_witness",
                )
            ),
        },
        "sources": hashes,
    }
    truth = cohort(paired, refs)
    out = root / "swap_assignment"
    rows = [
        diagnose(i, src, root, truth[i - 1])
        for i in (PILOT if first else range(1, 501))
    ]
    t = {} if first else tables(rows)
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if (
            old != stamp
            or any(
                checked(out, idx, r["rank"])
                != {**r, "source": digest(out / "protocol.json")}
                for r in rows
            )
            or any(
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
                for k, v in t.items()
            )
        ):
            raise ValueError("Assignment drift")
        print("Verified assignment costs and counts")
        return
    seal(out, stamp, rows, first, t)
    print("diagnosed", sum(bool(r["tags"]) for r in rows))
    for v in t.values():
        print(render(v).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
