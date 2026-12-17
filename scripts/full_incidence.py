"""Complete training-relative incidence labels for the entire 500-image cohort."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from check_slot_incidence import (
    graph,
    isomorphic,
    reference,
    signature_key,
    trace,
    training,
)
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature

from sewable.gen.stitch_program import compact

STAGES = ("panels", "counts", "degrees", "incidence", "seen")
ERRORS = ("panels", "stitches", "degrees", "multiplicity", "correct")


def support(data, bank, panels, counts):
    d = signature_key(data)
    if len(d) not in panels:
        return "panels"
    if (len(d), sum(d) // 2) not in counts:
        return "counts"
    if d not in bank:
        return "degrees"
    q = graph(data)
    return "seen" if any(isomorphic(q, v) for v in bank[d]) else "incidence"


def outcome(p, t):
    if len(p[0]) != len(t[0]):
        return "panels"
    if len(p[1]) != len(t[1]):
        return "stitches"
    if signature_key(p) != signature_key(t):
        return "degrees"
    return "correct" if isomorphic(graph(p), graph(t)) else "multiplicity"


def evaluate(i, plan, top, grade, ref, bank, panels, counts):
    p = trace(plan["plans"]["joint"]["actions"])
    t = reference(ref["geometry_text"])
    target, generated = [support(d, bank, panels, counts) for d in (t, p)]
    novel = target != "seen"
    flags = top["tags"]
    if (
        grade["tags"] != flags
        or (i > 112) != ("prior" in flags)
        or (i > 112 and novel != ("new_graph" in flags))
        or (novel and ("new_order" not in flags or "unseen" not in flags))
    ):
        raise ValueError("Changed historical novelty")
    why = outcome(p, t)
    z = top["results"]["joint"]
    if (why == "correct") != bool(z["incidence"]) or (
        why == "correct" and target != generated
    ):
        raise ValueError("Graph disagreement")
    totals = {
        "generated_novel": int(generated != "seen"),
        **{"miss_" + k: int(why == k) for k in ERRORS[:-1]},
        **{k: z[k] for k in ("incidence", "oriented", "exact")},
    }
    for k in ("separate", "interval"):
        a = grade["scores"][k]
        if a["complete"] > z["incidence"]:
            raise ValueError("Impossible coverage")
        totals.update({k + "_" + v: a[v] for v in ("complete", "verified", "joint")})
    return {"target": target, "generated": generated, "totals": totals}


def tables(rows):
    result = []
    for split, part in (
        ("all", rows),
        ("prior", [r for r in rows if r["rank"] > 112]),
        ("early", [r for r in rows if r["rank"] <= 112]),
    ):
        for kind in ("all", "novel", *STAGES):
            g = [
                r["totals"]
                for r in part
                if kind == "all"
                or (kind == "novel" and r["target"] != "seen")
                or r["target"] == kind
            ]
            if (
                len(rows) == 500
                and split == "prior"
                and kind == "novel"
                and len(g) != 34
            ):
                raise ValueError("Legacy stratum")
            result.append(
                {
                    "split": split,
                    "target": kind,
                    "n": len(g),
                    **{k: sum(x[k] for x in g) for k in rows[0]["totals"]},
                }
            )
    return {"full_incidence.csv": result}


def run(data, root, paired, refs, first, published):
    private(root)
    out = root / "full_incidence"
    sources = {
        "plans": "plan_conditional_links",
        "topology": "grade_conditional_links",
        "cone_grade": "grade_cone",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    (_, f), (_, g), (m, h) = src.values()
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if (
        m["sources"]["topology"] != hashes["topology"]
        or m["refs"] != digest(refs)
        or m["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed cohort")
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/full-incidence.md")),
        "sources": hashes,
        "training": digest(data / "protocol.json"),
        "shapes": digest(data / "shapes.npz"),
        "helpers": {
            **m["helpers"],
            **signature((*sources.values(), "check_slot_incidence")),
        },
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed protocol")
        rows = [checked(out, idx, i) for i in range(1, 501)]
        for name, table in tables(rows).items():
            if (
                render(table) != (out / "all" / name).read_bytes()
                or render(table) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed counts")
        print("Verified graph coverage")
        return
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    bank = training(data, m["paired"])
    panels = {len(d) for d in bank}
    counts = {(len(d), sum(d) // 2) for d in bank}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        p, t, z = [checked(root / k, idx, i) for k, (_, idx) in src.items()]
        if z["input"]["topology"] != g[name] or t["input"][0] != f[name]:
            raise ValueError("Unpaired")
        result = evaluate(i, p, t, z, truth[i - 1], bank, panels, counts)
        rows.append({"rank": i, "input": [f[name], g[name], h[name]], **result})
    summary = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    for row in rows:
        i = row["rank"]
        name = f"case_{i:03d}.json"
        row["source"] = digest(out / "protocol.json")
        row = json.loads(compact(row))
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, summary)
    print(render(summary["full_incidence.csv"][:7]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
