"""Cost of fixing shared predicted panel identities, retaining every generated design."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import name
from audit_boundary_bundles import restore
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.eval.metrics import UNMATCHED_COST, _geoms, chamfer_2d, match_edges
from sewable.gen.stitch_program import compact


def assign(cost, pred, true):
    if (
        len(set(pred)) != len(pred)
        or len(set(true)) != len(true)
        or cost.shape != (len(pred), len(true))
    ):
        raise ValueError("Non-unique labels or missing columns")

    def best(x, y):
        a, b = linear_sum_assignment(cost[np.ix_(x, y)])
        return [(x[i], y[j]) for i, j in zip(a, b, strict=True)]

    original = best(list(range(len(pred))), list(range(len(true))))
    locked = [(i, true.index(s)) for i, s in enumerate(pred) if s in true]
    rest = best(
        [i for i, s in enumerate(pred) if s not in true],
        [j for j, s in enumerate(true) if s not in pred],
    )
    return sorted(original), sorted(locked + rest), len(locked)


def compare(p, gt, slots, claims):
    names = {name(i): k[0] for i, k in enumerate(sorted(slots))}
    x, y = [_geoms(q, 2.0, "centroid") for q in (p, gt)]
    z = np.array([[chamfer_2d(a.samples, b.samples) for b in y] for a in x])
    z = np.where(np.isfinite(z), z, UNMATCHED_COST)
    left, right, locked = assign(z, [names[a.name] for a in x], [b.name for b in y])
    targets = {frozenset((tuple(s.a), tuple(s.b))) for s in gt.stitches}
    if len(left) != len(right) or len(targets) != len(gt.stitches):
        raise ValueError("Cardinality drift")
    cache = {}

    def evaluate(pairs):
        emap = {}
        for i, j in pairs:
            a = x[i].name
            b = y[j].name
            if (a, b) not in cache:
                cache[a, b] = match_edges(p.panels[a], gt.panels[b])
            for s, t in cache[a, b].items():
                emap[a, s] = (b, t)
        match = sum(
            frozenset((emap.get(tuple(s.a)), emap.get(tuple(s.b)))) in targets
            for s in p.stitches
        )
        return match, int(match == len(targets) == len(p.stitches) > 0)

    before, old = evaluate(left)
    after, new = evaluate(right)
    if old != claims["complete"] or before != claims["all_match"]:
        raise ValueError("Original transfer mismatch")
    changed = len(set(right) - set(left))
    ca, cb = [sum(float(z[i, j]) for i, j in r) for r in (left, right)]
    if cb < ca - 1e-6:
        raise ValueError("Beats minimum")
    gap = max(0.0, cb - ca)
    per = gap / changed if changed else 0.0
    return {
        "panels": len(left),
        "locked": locked,
        "changed": changed,
        "affected": int(bool(changed)),
        "before": before,
        "after": after,
        "old": old,
        "new": new,
        "gain": int(new > old),
        "loss": int(new < old),
        "base_um": round(1000 * ca),
        "excess_um": round(1000 * gap),
        "gain_le_one": int(new > old and per <= 1),
        "gain_le_three": int(new > old and per <= 3),
    }, {"original": left, "locked": right}


def run(paired, refs, root, out, first):
    def source(k, script):
        return inputs(root / k, "all", script)

    am, af = source("audit", "audit_boundary_bundles")
    dm, df = source("draw", "draw_boundary_bundles")
    bm, bf = source("blind", "decode_boundary_bundles")
    cm, cf = source("claims", "score_bundle_claims")
    rm, rf = source("roles", "read_bundle_roles")
    um, uf = source("correspondence_json", "diagnose_bundle_correspondence")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and cm["refs"] == am["refs"] == digest(refs)
        and dm["paired"] == bm["paired"] == digest(paired / "paired.json")
        and bm["fit"] == am["fit"] == digest(root / "fit/all/done.json")
        and rm["draw"] == digest(root / "draw/all/done.json")
        and cm["roles"] == digest(root / "roles/all/done.json")
        and um["sources"]
        == [
            digest(root / k / "all/done.json")
            for k in ("audit", "claims", "draw", "blind")
        ]
    ):
        raise ValueError("Mixed sources")
    net = read(root / "fit/all/done.json")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_port_stream",
                    "score_coupled_images",
                    "audit_boundary_bundles",
                    "score_stitch_program",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "base": digest(root / "correspondence_json/all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "cost_bundle_identity")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        k = f"case_{i:03d}.json"
        a = checked(root / "audit", af, i)
        d = checked(root / "draw", df, i)
        pred = checked(root / "blind", bf, i)
        c = checked(root / "claims", cf, i)
        r = checked(root / "roles", rf, i)
        if not (
            a["input"] == d["input"] == bf[k]
            and c["roles"] == rf[k]
            and r["draw"] == df[k]
            and c["tags"] == a["tags"]
        ):
            raise ValueError("Mixed ranks")
        slots, _ = restore(net, pred["plans"]["joint"], False)
        obj = d["entries"][d["owners"]["joint"]]["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        gt, _ = reference(ref)
        values, proof = compare(p, gt, slots, c["claims"]["predicted"])
        tags = a["tags"] + [
            "correct_roster" if a["results"]["joint"]["roster"] else "wrong_roster"
        ]
        if a["results"]["joint"]["named_exact"]:
            tags.append("named_exact")
            known = checked(root / "correspondence_json", uf, i)["values"]
            if (
                values["after"] != known["named_match"]
                or values["new"] != known["named_complete"]
            ):
                raise ValueError("Named match drift")
        if values["gain"]:
            tags.append("gained")
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": stamp,
                    "claims": cf[k],
                    "tags": tags,
                    "values": values,
                    "proof": proof,
                }
            )
        )
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    result = []
    for tag in (
        "all",
        "unseen",
        "new_graph",
        "correct_roster",
        "wrong_roster",
        "named_exact",
        "gained",
    ):
        g = [r["values"] for r in rows if tag in r["tags"]]
        if g:
            result.append(
                dict(support=tag, n=len(g), **{k: sum(v[k] for v in g) for k in g[0]})
            )
    finish(out, "first" if first else "all", files, {"scores.csv": result})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["paired", "refs", "root", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
