"""Quantify what final seam lengths would have to lose to reconcile two programs."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_simultaneous import ARMS
from free_boundary_lengths import restore
from local_request_conflict import conflict_type
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_scale_conflicts import loss
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def inspect(entry, refs, old):
    d = entry["drawing"]
    if d["status"] != "ok":
        if not old["rejected"] or refs:
            raise ValueError("Missing drawing")
        return []
    obj = d["geometry"]
    ops = expand(obj, entry["rules"])
    proposed = {pair(*o[1:3]): o for o in ops}
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **entry["solution"]["step"])
    if len(ops) != len(proposed) or any(residual(q, o) > 3 for o in ops):
        raise ValueError("Expected own-program pass")
    bad = []
    for i, ref in enumerate(refs):
        failed = residual(q, ref) > 3
        if int(failed) != old["final"]["ref"][i]:
            raise ValueError("Replayed different violation")
        if not failed:
            continue
        key = pair(*ref[1:3])
        pred = proposed[key]
        lengths = [q.edge(x).length() for x in key]
        z = loss(key, [ref, pred], lengths)
        bad.append({"index": i, "kind": conflict_type(ref, pred), "fraction": z})
    return bad


def tables(rows):
    scores = []
    by_type = []
    for tag in ("all", "complete", "unseen"):
        g = [r for r in rows if tag == "all" or r[tag]]
        for arm in ARMS:
            all_bad = [x for r in g for x in r["errors"][arm]]
            common = {
                "support": tag,
                "method": arm,
                "n": len(g),
                "pinned": sum(r["pinned"] for r in g),
            }
            for name, group in [("all", all_bad)] + [
                (t, [x for x in all_bad if x["kind"] == t])
                for t in ("missed", "extra", "direction", "amount", "other")
            ]:
                counts = {"errors": len(group)}
                for v in (0, 10, 25, 50):
                    counts["over_" + str(v)] = sum(
                        x["fraction"] > v / 100 + 1e-9 for x in group
                    )
                if name == "all":
                    count = sum(bool(r["errors"][arm]) for r in g)
                    severe = sum(
                        any(x["fraction"] > 0.1 + 1e-9 for x in r["errors"][arm])
                        for r in g
                    )
                    scores.append(
                        dict(**common, **counts, affected=count, severe=severe)
                    )
                else:
                    by_type.append(dict(**common, metric=name, **counts))
    return {"scores.csv": scores, "types.csv": by_type}


def run(base, root, first):
    draw = root / "draw"
    audit = root / "audit"
    _, df = inputs(draw, "all", "draw_simultaneous")
    m, af = inputs(audit, "all", "audit_simultaneous")
    _, bf = inputs(base, "all", "grade_panel_vectors")
    if (
        m["draw"] != digest(draw / "all/done.json")
        or m["baseline"] != digest(base / "all/done.json")
        or not root.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Wrong inputs")
    out = root / "conflict"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "audit": digest(audit / "all/done.json"),
            "helpers": signature(
                (
                    "seam_scale_conflicts",
                    "local_request_conflict",
                    "draw_simultaneous",
                    "audit_simultaneous",
                    "free_boundary_lengths",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "repair_rectangular_panels",
                    "compare_visible_repairs",
                )
            ),
            "modules": m["modules"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "check_simultaneous_conflict")[1]
    rows = []
    saved = {}
    for i in range(1, 9 if first else 501):
        d = checked(draw, df, i)
        a = checked(audit, af, i)
        b = checked(base, bf, i)
        name = f"case_{i:03d}.json"
        if d["input"][0] != b["input"] or a["input"] != df[name]:
            raise ValueError("Wrong indices")
        trace = b["proof"]["late"]["initial"]
        refs = trace["ops"] if trace else []
        errors = {
            k: inspect(d["entries"][d["owners"][k]], refs, a["results"]["joint_" + k])
            for k in ARMS
        }
        row = {
            "source": stamp,
            "rank": i,
            "input": af[name],
            "errors": errors,
            "unseen": a["unseen"],
            "complete": b["scores"]["late"]["raw_complete"],
            "pinned": len(refs),
        }
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
