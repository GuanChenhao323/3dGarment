"""Evaluate the relaxed program bound on prior ease-capable readers, top plan only."""

import argparse
from pathlib import Path

import torch
from attach_joint_ease import ARMS
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from resolve_program_symmetry import align
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import expand

SOURCES = {
    "draw": "draw_conditional_links",
    "joint_ease": "attach_joint_ease",
    "audit_ease": "audit_joint_ease",
    "relabel_exact": "resolve_program_symmetry",
}


def audit(src, sig, ref):
    d, j, g, r = (src[k] for k in SOURCES)
    if (
        j["input"] != [d["input"], sig["draw"]]
        or any(g["input"][k] != sig[k] for k in ("draw", "joint_ease"))
        or r["input"]["draw"] != sig["draw"]
    ):
        raise ValueError("Changed drawings")
    item = d["drawings"][d["owners"]["joint"]]["entries"]["separate"]
    if item["rules"] != j["policies"]["separate"]:
        raise ValueError("Changed requests")
    obj = item["drawing"]["geometry"]
    req = expected(*reference(ref))
    links = [pair(*x[:2]) for x in obj["stitches"]]
    if len(links) == len(req):
        ops = {
            k: {pair(*o[1:3]): o for o in expand(obj, j["policies"][k])} for k in ARMS
        }
        results = align(links, ops, req)["methods"]
    else:
        results = {k: {"reason": "count"} for k in ARMS}
    if results["separate"]["reason"] != r["paths"][0]["methods"]["separate"]["reason"]:
        raise ValueError("Changed relaxation")
    values = {}
    for k in ARMS:
        a = g["scores"][k]
        z = results[k]
        possible = int(z["reason"] == "possible")
        if not a["joint"] <= a["full_rule"] <= possible:
            raise ValueError("Actual pass excluded")
        values[k] = {
            **{
                f: int(f == z["reason"])
                for f in ("count", "graph", "kind", "side", "three", "possible")
            },
            "eligible_complete": possible * a["complete"],
            "full_rule": a["full_rule"],
            "joint": a["joint"],
            "unmatched": possible * (1 - a["complete"]),
            "mismatched": possible * a["complete"] - a["full_rule"],
            "execution_gap": a["full_rule"] - a["joint"],
            "edits": z.get("edits", [0])[-1],
        }
    return {"values": values, "unseen": r["unseen"], "novel": r["novel"]}


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    out = root / "joint_ease_bound"
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "program_relabeling",
                "marginal_draw",
                "score_rule_recovery",
            )
        ),
        "origin": {k: digest(root / k / "all/done.json") for k in src},
        "paired": digest(paired / "paired.json"),
        "refs": digest(refs),
    }
    if any(
        src[k][0][v] != meta[v]
        for k in ("audit_ease", "relabel_exact")
        for v in ("paired", "refs")
    ):
        raise ValueError("Changed cohort")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        data = {k: checked(root / k, f, i) for k, (_, f) in src.items()}
        rows.append({"rank": i, "input": sig, **audit(data, sig, truth[i - 1])})
    table = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        g = [x for x in rows if tag == "all" or x[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed stratum")
        if g:
            for k in ARMS:
                table.append(
                    {
                        "support": tag,
                        "method": k,
                        "n": len(g),
                        **{
                            f: sum(r["values"][k][f] for r in g)
                            for f in g[0]["values"][k]
                        },
                    }
                )
    t = {"readerbound_scores.csv": table}
    part = "first" if first else "all"
    if not published:
        seal(out, meta, rows, first, t)
    old, index = inputs(out, part, Path(__file__).stem)
    if old != meta:
        raise ValueError("Changed experiment")
    for row in rows:
        if {**row, "source": digest(out / "protocol.json")} != checked(
            out, index, row["rank"]
        ):
            raise ValueError("Inconsistent cross")
    for name, data in t.items():
        path = out / part / name
        if path.read_bytes() != render(data) or (
            published and Path("reports", name).read_bytes() != render(data)
        ):
            raise ValueError("Different result")
        print(name, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
