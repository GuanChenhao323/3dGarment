"""Track complete named programs into whole-pattern execution using sealed records."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from verify_role_draw import BASE, METHODS

STAGES = (
    "rejected",
    "solver",
    "missing",
    "instruction",
    "execution",
    "independent",
    "success",
)
CONTROLS = ("measured", "mode", "shift")


def stage(v):
    if v["generation_rejected"] or v["relation_rejected"]:
        return "rejected"
    if v["solver_failed"]:
        return "solver"
    if not v["valid"]:
        raise ValueError("Unclassified failure")
    if not v["complete"]:
        return "missing"
    if not v["full_rule"]:
        return "instruction"
    if not v["self_pass"]:
        return "execution"
    if not v["verified"]:
        return "independent"
    return "success"


def names(block):
    a = block["program_latent"]
    return {
        "program": a["full_rule"],
        "mode": a["mode"],
        "measured": block["measured_latent"]["full_rule"],
        "shift": block["program_shift"]["full_rule"],
    }


def tables(rows):
    stages = []
    cross = []
    for m in METHODS:
        counts = Counter(stage(z[m]) for z, _ in rows)
        if counts["success"] != sum(z[m]["joint"] for z, _ in rows):
            raise ValueError("Wrong partition")
        stages.append(dict(method=m, n=len(rows), **{k: counts[k] for k in STAGES}))
    for control in CONTROLS:
        for a, b, tag in (
            (1, 0, "gain"),
            (0, 1, "loss"),
            (1, 1, "both"),
            (0, 0, "neither"),
        ):
            g = [
                (z["program"], z[control])
                for z, p in rows
                if p["program"] == a and p[control] == b
            ]
            counts = Counter(stage(u) for u, v in g)
            cross.append(
                dict(
                    control=control,
                    named=tag,
                    n=len(g),
                    **{k: counts[k] for k in STAGES},
                    gain=sum(u["joint"] > v["joint"] for u, v in g),
                    loss=sum(u["joint"] < v["joint"] for u, v in g),
                    control_success=sum(v["joint"] for u, v in g),
                )
            )
    return {"role_flow_stages.csv": stages, "role_flow_cross.csv": cross}


def run(root, published):
    private(root)
    a = root / "role_execution"
    b = root / "boundary_role_pool_grade"
    out = root / "role_flow"
    m, af = inputs(a, "all", "verify_role_draw")
    _, bf = inputs(b, "all", "grade_role_pool")
    if m["control"] != digest(b / "all/done.json") or m["control"] != BASE:
        raise ValueError("Different source")
    rows = []
    for i in range(1, 501):
        z, p = checked(a, af, i), checked(b, bf, i)
        if z["input"][1] != bf[f"case_{i:03d}.json"]:
            raise ValueError("Mismatched grade")
        rows.append((z["scores"], names(p["results"])))
    out.mkdir(exist_ok=True)
    t = tables(rows)
    hashes = {}
    for k, v in t.items():
        g = render(v)
        if not published and not (out / k).exists():
            with (out / k).open("xb") as f:
                f.write(g)
        if g != (out / k).read_bytes() or (
            published and g != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Wrong table")
        hashes[k] = digest(out / k)
        print(k, hashes[k])
    record_json(
        out / "done.json",
        {
            "code": digest(Path(__file__)),
            "spec": digest(Path("docs/role-execution-flow.md")),
            "inputs": [digest(d / "all/done.json") for d in (a, b)],
            "files": hashes,
        },
    )
    print(digest(out / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
