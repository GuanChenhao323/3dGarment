"""Pin reference addresses from the historic Prior assignment while both decoders change shape."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_simultaneous import ARMS, fetch, previous, setup
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def score(entry, refs, free):
    d = entry["drawing"]
    if d["status"] != "ok":
        return {"rejected": 1}
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = expand(obj, entry["rules"])
    if not ops:
        raise ValueError("Empty generated requests")
    lut = {pair(*o[1:3]): i for i, o in enumerate(ops)}
    ids = [lut[pair(*o[1:3])] for o in refs]
    if len(lut) != len(ops) or len(set(ids)) != len(refs):
        raise ValueError("Nonunique seam")
    shift = max(
        np.abs(np.array(a["verts"]) - b["verts"]).sum(axis=1).max()
        for a, b in zip(obj["panels"], free["panels"], strict=True)
    )
    result = {
        "rejected": 0,
        "requests": len(ops),
        "pinned": len(ids),
        "shift_um": round(1000 * shift),
        "stalled": entry.get("stats", {}).get("stalled", 0),
    }
    if entry["solution"]["status"] != "ok":
        raise ValueError("Missing projected drawing")
    q = restore(p, **entry["solution"]["step"])
    for stage, shape in (("draft", p), ("final", q)):
        own = [int(residual(shape, o) > 3) for o in ops]
        bad = [int(residual(shape, o) > 3) for o in refs]
        result[stage] = {"own": own, "ref": bad, "selected": [own[i] for i in ids]}
    return result


def table(rows):
    summary = []
    changes = []
    for tag in ("all", "unseen"):
        g = [r for r in rows if tag == "all" or r["unseen"]]
        for key in g[0]["results"]:
            items = [r["results"][key] for r in g]
            ok = [r for r in items if not r["rejected"]]
            for stage in ("draft", "final"):
                cases = [r[stage] for r in ok]
                hits = [
                    (e, f)
                    for r in cases
                    for e, f in zip(r["selected"], r["ref"], strict=True)
                ]
                stats = {
                    "support": tag,
                    "method": key,
                    "metric": stage,
                    "n": len(g),
                    "valid": len(ok),
                    "rejected": len(g) - len(ok),
                    "own_pass": sum(not any(r["own"]) for r in cases),
                    "requests": sum(r["requests"] for r in ok),
                    "own_over": sum(sum(r["own"]) for r in cases),
                    "pinned": len(hits),
                    "ref_over": sum(f for _, f in hits),
                    "own_only": hits.count((0, 1)),
                    "ref_only": hits.count((1, 0)),
                    "both_pass": hits.count((0, 0)),
                    "both_fail": hits.count((1, 1)),
                    "shift_um": round(sum(r["shift_um"] for r in ok) / max(1, len(ok))),
                    "stalled": sum(r["stalled"] for r in ok),
                }
                summary.append(stats)
        for arm in ARMS:
            a = "two_" + arm
            b = "joint_" + arm
            compared = [
                (r["results"][a], r["results"][b])
                for r in g
                if not r["results"][a]["rejected"] and not r["results"][b]["rejected"]
            ]
            for stage in ("draft", "final"):
                for what in ("own", "ref"):
                    pair_list = [(x[stage][what], y[stage][what]) for x, y in compared]
                    links = [
                        (u, v)
                        for old, new in pair_list
                        for u, v in zip(old, new, strict=True)
                    ]
                    delta = [sum(old) - sum(new) for old, new in pair_list]
                    changes.append(
                        {
                            "support": tag,
                            "method": b,
                            "control": a,
                            "metric": stage + "_" + what,
                            "n": len(g),
                            "paired": len(compared),
                            "seams": len(links),
                            "fix": links.count((1, 0)),
                            "harm": links.count((0, 1)),
                            "better": sum(v > 0 for v in delta),
                            "worse": sum(v < 0 for v in delta),
                            "same": delta.count(0),
                        }
                    )
    return {"scores.csv": summary, "changes.csv": changes}


def run(vec, source, control, base, grade, root, first):
    roots, files, hashes = setup(vec, source, control)
    draw = root / "draw"
    meta, pf = inputs(draw, "all", "draw_simultaneous")
    gm, gf = inputs(grade, "all", "grade_geometry_controls")
    _, bf = inputs(base, "all", "grade_panel_vectors")
    if (
        meta["inputs"] != hashes
        or meta["plan"] != digest(Path("docs/simultaneous-closure.md"))
        or gm["inputs"][:4]
        != [digest(p / "protocol.json") for p in (control, vec, base, source)]
        or not root.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Wrong sources")
    out = root / "audit"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "draw": digest(draw / "all/done.json"),
            "baseline": digest(base / "all/done.json"),
            "control": digest(grade / "all/done.json"),
            "helpers": signature(
                (
                    "draw_simultaneous",
                    "free_boundary_lengths",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "repair_rectangular_panels",
                    "compare_visible_repairs",
                )
            ),
            "modules": {
                **meta["modules"],
                "check/seamline": digest(Path("sewable/check/seamline.py")),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "audit_simultaneous")[1]
    saved = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name, hh, block = fetch(roots, files, i)
        d = checked(draw, pf, i)
        b = checked(base, bf, i)
        g = checked(grade, gf, i)
        if (
            d["input"] != hh
            or b["input"] != hh[0]
            or g["input"][:4] != [hh[2], hh[0], bf[name], hh[1]]
        ):
            raise ValueError("Mixed sources")
        anchor = b["proof"]["late"]["initial"]
        refs = anchor["ops"] if anchor else []
        v, s, c = block
        free = v["drafts"]["free"]["drawing"].get("geometry")
        results = {}
        for m in ARMS:
            a = previous(m, s, c)
            z = d["entries"][d["owners"][m]]
            if a["rules"] != z["rules"]:
                raise ValueError("Rule drift")
            old = score(a, refs, free)
            if (
                not old["rejected"]
                and sum(old["final"]["ref"]) != g["scores"][m]["pinned_over"]
            ):
                raise ValueError("Failed old replay")
            results["two_" + m] = old
            results["joint_" + m] = score(z, refs, free)
        row = {
            "source": stamp,
            "rank": i,
            "input": pf[name],
            "unseen": g["unseen"],
            "results": results,
        }
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 100 == 0:
            print("audit", i, flush=True)
    finish(out, "first" if first else "all", saved, table(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("vec", "source", "control", "base", "grade", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
