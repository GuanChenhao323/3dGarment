"""Check whether allocating lengths before closure removes endpoint exclusions."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from minimum_seam_radius import individual
from ordered_maps import alternatives, bounds, local_scores
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from screen_panel_edits import accepts, lengths
from seam_fragments import signature
from seam_reach import floor_error
from stitch_topology import structure

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "draw": "draw_conditional_links",
    "neutral_joint": "project_neutral_joint",
    "cone_draw": "draw_cone",
    "ordered_radius": "audit_neutral_order",
}
MODES = ("interval", "separate", "ease_count", "erase")
KEYS = (
    "endpoint_any",
    "direction_any",
    "possible",
    "robust",
    "rule_any",
    "rule_all",
    "joint_any",
    "joint_all",
    "clean",
    "own",
)


def check_item(obj, sol, ops, graph, blocks, truth):
    out = dict.fromkeys(KEYS, 0)
    if sol["status"] != "ok":
        return out
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **sol["step"])
    addrs = {v for a, b, _ in graph[1] for v in (a, b)}
    lens = lengths(q, addrs)
    ranges = {v: individual(p.edge(v), 10.0) for v in addrs}

    def inspect(m):
        okay = [True, True]
        for a, b, _ in graph[1]:
            if a not in m:
                continue
            kind, side, val, _ = truth[tuple(sorted((m[a], m[b])))]
            if m[b] == side:
                a, b = b, a
            op = [kind, a, b, val]
            for j in range(2):
                okay[j] &= floor_error(op, ranges[a][j], ranges[b][j]) <= 3.000001
        return okay + local_scores(m, ops, lens, truth)

    (endpoint, _), (direction, _), (a, b), (c, d), (e, f) = bounds(blocks, inspect)
    if not b <= a <= direction <= endpoint:
        raise ValueError("Impossible achieved length")
    clean = int(not failures(q))
    own = int(accepts(ops, lens))
    return dict(
        zip(
            KEYS,
            [
                endpoint,
                direction,
                a,
                b,
                c,
                d,
                e * own * clean,
                f * own * clean,
                clean,
                own,
            ],
            strict=True,
        )
    )


def evaluate(b, u, c, z, ref):
    obj = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]["geometry"]
    graph = structure(obj)
    target = structure(json.loads(ref["geometry_text"]))
    ordered = z["oriented"]
    if ordered:
        blocks = alternatives(graph, target)
        truth = expected(*reference(ref))
    scores = {}
    cache = {}
    for k in MODES:
        base = "interval" if k == "erase" else k
        entry = c["entries"][c["owners"][k]]
        if entry["rules"] != u["rules"][base]:
            raise ValueError("Changed requests")
        drawing = entry["drawing"]
        if drawing["status"] == "ok" and structure(drawing["geometry"]) != graph:
            raise ValueError("Changed addresses")
        if not ordered:
            continue
        ops = expand(obj, entry["rules"])
        for stage, geom, sol in (
            ("before", obj, u["solutions"][base]),
            ("after", drawing.get("geometry"), entry["solution"]),
        ):
            key = compact([geom, ops, sol])
            if key not in cache:
                cache[key] = check_item(geom, sol, ops, graph, blocks, truth)
            s = cache[key]
            if stage == "before" and any(
                z["scores"][base][f] != v for f, v in s.items()
            ):
                raise ValueError("Different neutral outcome")
            scores.setdefault(k, {})[stage] = s
    return {"ordered": ordered, "complete": z["complete"], "scores": scores}


def compare(rows, method, control=None):
    before = [
        r["scores"][control or method]["after" if control else "before"]
        for r in rows
        if r["ordered"]
    ]
    after = [r["scores"][method]["after"] for r in rows if r["ordered"]]
    result = {
        "method": method,
        "control": control or "neutral",
        "n": len(rows),
        "ordered": len(before),
    }
    for key in ("endpoint_any", "possible", "robust", "joint_any", "rule_any"):
        result[key + "_base"] = sum(v[key] for v in before)
        result[key + "_new"] = sum(v[key] for v in after)
        result[key + "_gain"] = sum(
            a[key] < b[key] for a, b in zip(before, after, strict=True)
        )
        result[key + "_loss"] = sum(
            a[key] > b[key] for a, b in zip(before, after, strict=True)
        )
    result["gain_from_blocked"] = sum(
        not a["endpoint_any"] and b["possible"]
        for a, b in zip(before, after, strict=True)
    )
    result["loss_to_blocked"] = sum(
        a["possible"] and not b["endpoint_any"]
        for a, b in zip(before, after, strict=True)
    )
    return result


def tables(rows):
    groups = {
        "all": rows,
        "ordered": [r for r in rows if r["ordered"]],
        "missing": [r for r in rows if r["ordered"] and not r["complete"]],
        "unseen": [r for r in rows if r["ordered"] and "unseen" in r["tags"]],
    }
    if len(rows) == 500 and [len(v) for v in groups.values()] != [500, 301, 127, 29]:
        raise ValueError("Changed support")
    data = []
    for label, g in groups.items():
        if not g:
            continue
        for k in MODES:
            data.append({"support": label, **compare(g, k)})
        for control in ("erase", "ease_count", "separate"):
            data.append({"support": label, **compare(g, "interval", control)})
    return {"mechanism.csv": data}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "order_allocation"
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    m = src["ordered_radius"][0]
    grade = read(root / "neutral_grade/protocol.json")
    if m["sources"]["neutral_grade"] != digest(root / "neutral_grade/all/done.json"):
        raise ValueError("Different neutral grades")
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if (
        grade["paired"] != digest(paired / "paired.json")
        or grade["refs"] != digest(refs)
        or any(hashes[k] != v for k, v in m["sources"].items() if k in hashes)
    ):
        raise ValueError("Changed cohort")
    meta = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/order-allocation.md")),
        "sources": hashes,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "ordered_maps",
                    "minimum_seam_radius",
                    "seam_reach",
                    "audit_edge_assignment",
                    "edge_assignment_gap",
                    "audit_sewn_order",
                    "match_witness",
                    "screen_panel_edits",
                    "free_boundary_lengths",
                )
            ),
        },
    }
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Stale scores")
        rows = [checked(out, f, i) for i in range(1, 501)]
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != Path("reports/order_" + k).read_bytes()
            ):
                raise ValueError("Changed summaries")
        print("Verified correspondence tables")
        return
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        b, u, n, z = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(
            sig[k] != v for row in (n, z) for k, v in row["input"].items() if k in sig
        ):
            raise ValueError("Wrong inputs")
        outcome = evaluate(b, u, n, z, truth[i - 1])
        rows.append({"rank": i, "input": sig, "tags": z["tags"], **outcome})
        if i % 50 == 0:
            print("audited", i, flush=True)
    data = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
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
    finish(out, "first" if first else "all", saved, data)
    for v in data.values():
        print(render([r for r in v if r["support"] == "all"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
