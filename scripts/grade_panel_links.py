"""Independently rematch each changed drawing and its frozen parent."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_links import replay
from draw_port_stream import checked
from grade_port_stream import RULES, evaluate
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

METRICS = (
    "complete",
    "t1_fail",
    "t2",
    "verified",
    "exact_verified",
    "iou_ppm",
    "f1_ppm",
    "over",
    "matched",
)


def reassess(ref, anchor, parent, trial):
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    saved = []
    for entry in (parent, trial):
        d = entry["drawing"]
        exact = int(contour_key(*structure(d["geometry"])) == target)
        scores, trace = evaluate(
            ref,
            target,
            truth,
            {"drawing": d, "solutions": dict.fromkeys(RULES, entry["solution"])},
            exact,
        )
        z = scores["program"]
        _, q = replay(entry)
        pinned = [int(residual(q, o) > 3) for o in anchor["ops"]] if anchor else []
        saved.append(
            {"scores": {k: z[k] for k in METRICS}, "proof": trace, "pinned": pinned}
        )
    if (
        parent["rules"] != trial["rules"]
        or saved[0]["pinned"] != saved[1]["pinned"]
        or not saved[0]["scores"]["t1_fail"]
        or saved[1]["scores"]["t1_fail"]
    ):
        raise ValueError("Unexpected cutting or seam outcome")
    return saved


def tables(rows):
    scores = []
    pairs = []
    for group in ("all", "complete", "unseen"):
        g = [r for r in rows if r["eligible"] and (group == "all" or r[group])]
        if not g:
            continue
        changed = [r for r in g if r["stats"]["changed"]]
        s = {
            k: sum(r["stats"][k] for r in g)
            for k in (
                "valid",
                "cut",
                "changed",
                "probes",
                "spike",
                "crossing",
                "tiny",
                "declined",
            )
        }
        for k in ("bound_um", "vertex_um", "drift_nm", "declined_nm"):
            s[k] = max(r["stats"][k] for r in g)
        for k in ("spike", "crossing", "tiny"):
            s["fixed_" + k] = sum(r["stats"][k] for r in changed)
        scores.append(
            dict(
                support=group,
                n=len(g),
                **s,
                pinned=sum(len(r["results"][0]["pinned"]) for r in changed),
            )
        )
        for f in METRICS:
            v = [tuple(obj["scores"][f] for obj in r["results"]) for r in changed]
            before = sum(a for a, b in v)
            after = sum(b for a, b in v)
            pairs.append(
                {
                    "support": group,
                    "metric": f,
                    "n": len(g),
                    "changed": len(v),
                    "before": before,
                    "after": after,
                    "delta": after - before,
                    "higher": sum(a < b for a, b in v),
                    "lower": sum(a > b for a, b in v),
                    "same": len(g) - sum(a != b for a, b in v),
                }
            )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, base, root, privileged, first):
    tag = "supplied_guard" if privileged else "guard"
    part = "first" if first else "all"
    inp = root / ("supply" if privileged else "draw")
    src = "supply_simultaneous" if privileged else "draw_simultaneous"
    key = "both" if privileged else "separate"
    out = root / (tag + "_grade")
    sources = (inp, root / tag, base, root / "audit")
    names = (src, "draw_panel_links", "grade_panel_vectors", "audit_simultaneous")
    meta, ff = zip(
        *(
            inputs(p, part if i == 1 else "all", s)
            for i, (p, s) in enumerate(zip(sources, names, strict=True))
        ),
        strict=True,
    )
    if (
        meta[1]["archive"] != digest(inp / "all/done.json")
        or meta[1]["key"] != key
        or meta[2]["refs"] != digest(refs)
        or meta[3]["baseline"] != digest(base / "all/done.json")
        or not root.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Wrong sources")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": [digest(p / "protocol.json") for p in sources],
            "refs": digest(refs),
            "paired": digest(paired / "paired.json"),
            "helpers": {
                **meta[1]["helpers"],
                **signature(
                    (
                        *names,
                        "score_coupled_images",
                        "score_stitch_vertex",
                        "grade_port_stream",
                        "stitch_topology",
                        "run_free_boundary",
                    )
                ),
            },
            "modules": {
                **meta[1]["modules"],
                "eval/metrics": digest(Path("sewable/eval/metrics.py")),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "grade_panel_links")[1]
    saved = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        sig = [f[name] for f in ff]
        p, d, b, a = [checked(v, f, i) for v, f in zip(sources, ff, strict=True)]
        if (
            d["input"] != sig[0]
            or (
                not privileged and (p["input"][0] != b["input"] or a["input"] != sig[0])
            )
            or (privileged and (p["input"][1] != sig[2] or p["input"][2] != a["input"]))
        ):
            raise ValueError("Mixed drawings")
        z = d.get("stats", {})
        data = []
        if z.get("changed"):
            data = reassess(
                ref,
                b["proof"]["late"]["initial"],
                p["entries"][p["owners"][key]],
                d["entry"],
            )
            if privileged and any(
                data[0]["scores"][f] != p["scores"][p["owners"][key]][f]
                for f in METRICS
            ):
                raise ValueError("Changed baseline")
        row = json.loads(
            compact(
                {
                    "source": stamp,
                    "rank": i,
                    "input": sig,
                    "unseen": a["unseen"],
                    "complete": b["scores"]["late"]["raw_complete"],
                    "eligible": d["eligible"],
                    "stats": z,
                    "results": data,
                }
            )
        )
        if old and i <= 8 and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 50 == 0:
            print(tag, i, flush=True)
    finish(out, part, saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--privileged", action="store_true")
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
