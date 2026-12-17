"""Independently verify sealed redraws, retaining rejected and unsupported cases."""

import argparse
import json
from pathlib import Path

from audit_sewn_order import levels
from compare_vertex_transfer import inputs
from cross_generator_coverage import FLAGS
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_cone import (
    as_trace,
    cohort,
    expected,
    failures,
    geometry,
    initial,
    mapping_of,
    program,
    reference,
    structure,
)
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from redraw_drafts import ARMS, DRAW
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "redraw_drafts": "redraw_drafts",
    "cross_generator": "cross_generator_coverage",
    "draw": "draw_conditional_links",
    "typed_construction_grade": "grade_typed_construction",
    "topology": "grade_conditional_links",
}
CROSS = "3374218b542a5ea34b3f2969b63bcb63eb150968e59809ea8de426b30fb0e828"
BASE = "b617f677f3075f88092262ca665cb529bab419886004ad205353f5ba9c468c4e"
METRICS = (
    "valid",
    "complete",
    "matched",
    "t2",
    "strict",
    "verified",
    "exact_verified",
    "t1_fail",
    "over",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
    "self_pass",
    "full_rule",
    "joint",
    "exact_joint",
    "solver_failed",
    "relation_rejected",
)
FAIL = ("rejected", "unsupported", "drawing_failed")


def blank(status):
    if status not in FAIL:
        raise ValueError("Unknown rejection")
    a = dict.fromkeys((*METRICS, *FAIL, "incidence", "incidence_verified"), 0)
    a[status] = 1
    return {"scores": a, "proof": None}


def project_metrics(z, top):
    a = {k: z[k] for k in METRICS}
    a.update(dict.fromkeys(FAIL, 0))
    a["incidence"] = top["incidence"]
    a["incidence_verified"] = a["incidence"] * z["verified"]
    if (
        z["joint"] != z["verified"] * z["self_pass"] * z["full_rule"]
        or z["peak_um"] > 10000
    ):
        raise ValueError("Inconsistent score")
    return a


def assess(item, ref, truth, target, top):
    d = item["drawing"]
    if d["status"] != "ok":
        if item["solution"]["status"] != "generation_rejected":
            raise ValueError("Unexpected failure")
        return blank("drawing_failed")
    obj = d["geometry"]
    t = levels(structure(obj), target)
    if any(t[k] != top[k] for k in FLAGS):
        raise ValueError("Changed structure")
    base, tr, p = initial(d, *truth, None)
    trace = as_trace(tr)
    ctx = mapping_of(p, ref, trace)
    z, q, detail = geometry(
        p, ctx, trace, base, failures(p), item["solution"], t["exact"]
    )
    ops = expand(obj, item["rules"])
    s = program(q, z, ops, expected(*truth), obj["stitches"], trace, t["exact"])
    return {"scores": project_metrics(s, t), "proof": {"initial": tr, "final": detail}}


def grade(i, items, sig, ref):
    a, c, b, g, t = items
    if not (
        a["input"]["draw"] == g["input"]["draw"] == sig["draw"]
        and a["input"]["plans"] == b["input"] == t["input"][0]
        and g["input"]["topology"] == c["input"]["topology"] == sig["topology"]
        and c["unseen"] == int("unseen" in g["tags"])
    ):
        raise ValueError("Wrong image")
    target = structure(json.loads(ref["geometry_text"]))
    truth = reference(ref)
    z = c["scores"]
    joint = t["results"]["joint"]
    base = project_metrics(g["scores"]["separate"], joint)
    if i in PILOT:
        obj = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
        replay = assess(obj, ref, truth, target, joint)
        if base != replay["scores"] or compact(g["proof"]["separate"]) != compact(
            replay["proof"]
        ):
            raise ValueError("Original control drift")
    scores = {"joint": base}
    proof = {"joint": {"owner": "separate"}}
    for k in ARMS:
        record = a["records"][k]
        owner = record["owner"]
        if owner is None:
            if record["status"] == "rejected" and any(z[k].values()):
                raise ValueError("Changed rejection")
            v = blank(record["status"])
        elif owner != k:
            if any(
                z[owner if owner != "joint" else "menu"][m] != z[k][m] for m in FLAGS
            ):
                raise ValueError("Wrong cache")
            v = {"scores": scores[owner], "proof": {"owner": owner}}
        else:
            v = assess(a["entries"][k], ref, truth, target, z[k])
        scores[k] = v["scores"]
        proof[k] = v["proof"]
    tags = ["all"]
    if c["unseen"]:
        tags.append("unseen")
    if c["novel"]:
        tags.append("novel")
    if not z["menu"]["complete"]:
        tags.append("missing")
    if not z["menu"]["incidence"]:
        tags.append("wrong")
        if z["either"]["incidence"]:
            tags.append("opportunity")
    return {
        "scores": scores,
        "proof": proof,
        "tags": tags,
        "group": g["exact"],
        "prior": {k: z[k] for k in ARMS},
    }


def run(root, paired, refs, first):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["redraw_drafts"][0]
    if not (
        hashes["draw"] == meta["sources"]["draw"] == DRAW
        and hashes["typed_construction_grade"] == BASE
        and hashes["cross_generator"] == CROSS
        and src["topology"][0]["refs"] == digest(refs)
        and meta["plan"] == digest(Path("docs/redraw-drafts.md"))
        and digest(paired / "paired.json")
        == "2b394dcef6fea59872b62f3a9c6fbd92024c651aced4e9a7859a18d65538020f"
    ):
        raise ValueError("Different comparison")
    stamp = {
        "code": digest(Path(__file__)),
        "sources": hashes,
        "plan": meta["plan"],
        "helpers": {
            **meta["helpers"],
            **src["typed_construction_grade"][0]["helpers"],
            **signature((*SOURCES.values(), "grade_cone", "audit_sewn_order")),
        },
    }
    out = root / "grade_redraw"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        r = grade(i, items, sig, truth[i - 1])
        row = json.loads(compact({"rank": i, "input": sig, "source": h, **r}))
        if old and i in PILOT and row != checked(out, old, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("verified", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
