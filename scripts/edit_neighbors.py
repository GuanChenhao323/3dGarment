"""Test whether geometric preservation can substitute for surrounding instructions."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_message_edit import audit
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_edit_readback import rows_for, upstream
from draw_port_stream import checked
from edit_message_amount import lengths
from execute_message_edit import parent, replay
from free_pair_readout import project
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

PLAN = Path("docs/edit-neighbors.md")
NEW = ("single", "proportional")
ARMS = ("read", "visible", *NEW)


def commands(p, donor, receiver):
    x, y = lengths(p, ["gather", donor, receiver])
    target = ["gather", donor, receiver, 1.05 * max(1.0, x / y)]
    key = pair(donor, receiver)
    all_ops = []
    for s in p.stitches:
        a, b = pair(s.a, s.b)
        if (a, b) == key:
            all_ops.append(target)
            continue
        u, v = lengths(p, [None, a, b])
        if u < v:
            a, b, u, v = b, a, v, u
        all_ops.append(["gather", a, b, u / v])
    if sum(pair(*t[1:3]) == key for t in all_ops) != 1:
        raise ValueError("Wrong addressed seam")
    return {
        "single": [target],
        "proportional": sorted(all_ops, key=lambda t: pair(*t[1:3])),
    }


def solve(d, e, blind, test):
    if blind["status"] != e["status"]:
        raise ValueError("Changed selection")
    if e["status"] != "ok":
        return {"status": e["status"]}
    p, ops, j = parent(d, e)
    requests = commands(p, *ops[j][1:3])
    target = requests["single"][0]
    if j != blind["index"] or any(
        target not in blind["requests"][k] for k in ("read", "visible")
    ):
        raise ValueError("Measured ratio changed")
    if test:
        replayed = project({k: blind["requests"][k] for k in ("read", "visible")}, p)
        if any(
            json.loads(compact(v)) != blind["steps"][k] for k, v in replayed.items()
        ):
            raise ValueError("Original solve changed")
    steps = project(requests, p)
    before = failures(p)
    stats = {}
    for k, r in steps.items():
        q = replay(p, r)
        if q is not None:
            cut = failures(q)
            if cut - before:
                raise ValueError("New cutting failure")
            stats[k] = {"cut_fail": int(bool(cut))}
    return {"status": "ok", "requests": requests, "steps": steps, "stats": stats}


def grade(d, e, z, original, old, ref):
    info = {"status": old["status"]}
    if old["status"] != original["status"] or z["status"] != e["status"]:
        raise ValueError("Eligibility mismatch")
    if old["status"] != "stable":
        return info
    names = dict(zip(("repeat", "edit"), NEW, strict=True))
    swap = {
        "status": "ok",
        "steps": {k: z["steps"][a] for k, a in names.items()},
        "stats": {k: z["stats"].get(a) for k, a in names.items()},
    }
    result = json.loads(compact(audit(d, e, swap, ref)))
    if {k: v for k, v in result.items() if k != "methods"} != {
        k: v
        for k, v in original.items()
        if k not in ("methods", "source", "tags", "input", "rank")
    }:
        raise ValueError("Changed pre-edit audit")
    methods = {k: old["methods"][k] for k in ("read", "visible")}
    for k, a in names.items():
        methods[a] = {
            **result["methods"][k],
            "cut_fail": z["stats"].get(a, {}).get("cut_fail", 0),
        }
    info.update(
        methods=methods, **{k: result[k] for k in ("fresh", "correct", "complete")}
    )
    return info


def measures(r, k):
    v = r.get("methods", {}).get(k)
    if v is None:
        return dict.fromkeys(
            (
                "hit",
                "full",
                "clean",
                "harmed",
                "affected",
                "cut_fail",
                "failed",
                "changed",
            ),
            0,
        )
    out = {f: v[f] for f in ("hit", "full", "harmed", "cut_fail", "failed")}
    out.update(
        changed=1 - v["same"] - v["failed"],
        affected=int(v["harmed"] > 0),
        clean=int(v["hit"] and not v["cut_fail"] and not v["harmed"]),
    )
    if not (out["full"] <= out["clean"] <= out["hit"] <= v["same"] <= 1 - v["failed"]):
        raise ValueError("Inconsistent outcomes")
    return out


def tables(rows, first):
    totals, pairs = [], []
    stable = [r for r in rows if r["status"] == "stable"]
    fresh = [r for r in stable if r["fresh"]]
    complete = [r for r in fresh if r["correct"] and r["complete"]]
    groups = {
        "coverage": rows,
        "stable": stable,
        "fresh": fresh,
        "complete_correct_fresh": complete,
    }
    if not first and [len(g) for g in groups.values()] != [388, 134, 46, 26]:
        raise ValueError("Changed populations")
    for tag, g in groups.items():
        if not g:
            continue
        values = {k: [measures(r, k) for r in g] for k in ARMS}
        for k, v in values.items():
            sums = {f: sum(z[f] for z in v) for f in v[0]}
            totals.append(dict(support="all", metric=tag, method=k, n=len(g), **sums))
        for b in ARMS[1:]:
            fields = ("full", "hit", "clean", "affected", "harmed")
            a = values["read"]
            diff = np.array(
                [
                    [u[f] - v[f] for f in fields]
                    for u, v in zip(a, values[b], strict=True)
                ]
            )
            for f, x, (mid, lo, hi) in zip(fields, diff.T, interval(diff), strict=True):
                pairs.append(
                    {
                        "support": "all",
                        "metric": tag + "_" + f,
                        "method": "read",
                        "control": b,
                        "n": len(g),
                        "higher": int(sum(x > 0)),
                        "lower": int(sum(x < 0)),
                        "delta_ppm": int(mid),
                        "lo_ppm": int(lo),
                        "hi_ppm": int(hi),
                    }
                )
    return {"scores.csv": totals, "pairs.csv": pairs}


def run(root, paired, refs, first):
    private(root)
    grading = paired is not None
    if grading != (refs is not None):
        raise ValueError("Supply both evaluation inputs")
    meta, files, links = upstream(root)
    readers = {"readback_draw": "draw_edit_readback"}
    if grading:
        readers.update(
            audit_edit="audit_message_edit",
            readback_grade="grade_edit_readback",
            neighbor_draw="edit_neighbors",
        )
    for k, script in readers.items():
        m, files[k] = inputs(root / k, "all", script)
        if k == "readback_draw" and m["sources"] != links:
            raise ValueError("Different base")
        if (
            grading
            and k == "readback_grade"
            and (
                m["sources"] != links
                or m["refs"] != digest(refs)
                or m["paired"] != digest(paired / "paired.json")
            )
        ):
            raise ValueError("Different labels")
        if k == "neighbor_draw" and (
            m["plan"] != digest(PLAN)
            or m["sources"]
            != {
                k: v
                for k, v in links.items()
                if k not in ("audit_edit", "readback_grade")
            }
        ):
            raise ValueError("Different blind generation")
        links[k] = digest(root / k / "all/done.json")
        meta[k] = m
    out = root / ("neighbor_grade" if grading else "neighbor_draw")
    out.mkdir(exist_ok=True)
    base = meta["readback_grade" if grading else "readback_draw"]
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": digest(PLAN),
            "sources": links,
            "helpers": {
                **base["helpers"],
                **signature(tuple(set(readers.values()) - {"edit_neighbors"})),
            },
            "modules": base["modules"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "edit_neighbors")[1]
    truth = cohort(paired, refs) if grading else None
    saved = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, e, _v, sig = rows_for(root, files, i)
        src = {k: checked(root / k, files[k], i) for k in readers}
        if src["readback_draw"]["input"] != {
            k: v for k, v in sig.items() if k not in readers
        }:
            raise ValueError("Draw changed")
        if grading:
            if src["neighbor_draw"]["input"] != {
                k: v
                for k, v in sig.items()
                if k not in ("audit_edit", "readback_grade", "neighbor_draw")
            } or src["readback_grade"]["input"] != {
                k: v
                for k, v in sig.items()
                if k not in ("readback_grade", "neighbor_draw")
            }:
                raise ValueError("Not paired")
            result = grade(
                d,
                e,
                src["neighbor_draw"],
                src["audit_edit"],
                src["readback_grade"],
                truth[i - 1],
            )
        else:
            result = solve(d, e, src["readback_draw"], i <= 120)
        row = json.loads(compact(dict(rank=i, source=stamp, input=sig, **result)))
        if pilot and i <= 120 and row != checked(out, pilot, i):
            raise ValueError("Pilot mismatch")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 25 == 0:
            print("processed", i, flush=True)
    finish(
        out,
        "first" if first else "all",
        saved,
        tables(rows, first) if grading else None,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--paired", type=Path)
    ap.add_argument("--refs", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
