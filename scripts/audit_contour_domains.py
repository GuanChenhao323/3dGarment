"""Audit fixed-contour readdressing on two sealed image generation studies."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_edge_capacity import endpoints, shortage
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from contour_domains import search
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from seam_reach import floor_error, length_interval, locked
from solve_local_seam_graph import vertices

from sewable.eval.metrics import match_edges, match_panels
from sewable.gen.stitch_program import ARMS, compact

STAGES = ("any", "cycle", "fixed")
STATES = ("excluded", "assigned", "unknown")
FLAGS = (
    "valid",
    "complete",
    "insufficient_panels",
    "insufficient_edges",
    "capacity",
    "mapped",
    "matched",
    "links",
    "target",
    "available",
    "addressable",
    "address_pass",
    "matched_blocked",
    "available_blocked",
)
LIMIT = 96


def order(pattern):
    result = {}
    for name, p in pattern.panels.items():
        starts = {v[0]: j for j, v in enumerate(p.endpoints)}
        indices = []
        j = 0
        while j not in indices:
            indices.append(j)
            j = starts[p.endpoints[j][1]]
        if j != 0 or len(indices) != len(p.edges) or len(starts) != len(indices):
            raise ValueError("Noncyclic boundary")
        result[name] = indices
    return result


def audit(truth, text, arm, baseline):
    gt, graph = truth
    counts = dict.fromkeys(FLAGS, 0)
    counts["target"] = len(gt.stitches)
    result = {"counts": counts, "tests": {}}
    if not baseline["valid"]:
        if baseline["matched"] or baseline["complete"]:
            raise ValueError("Rejected links")
        return result
    p = parse_output(text, arm)[0]
    target = expected(gt, graph)
    ops = []
    for key, (kind, donor, value, _) in target.items():
        mate = next(k for k in key if k != donor)
        ops.append([kind, donor, mate, value])
    used = endpoints(target)
    rings = {
        t: [(t, j) for j in indices if (t, j) in used]
        for t, indices in order(gt).items()
    }
    rings = {t: ring for t, ring in rings.items() if ring}
    orient = order(p)
    sizes = {k: len(v) for k, v in orient.items()}
    absent, splits = shortage(sizes.values(), [len(v) for v in rings.values()])
    fixed = {b: a for a, b, _ in match_panels(p, gt)["pairs"]}
    inverse = {
        (t, j): (q, k)
        for t, q in fixed.items()
        for k, j in match_edges(p.panels[q], gt.panels[t]).items()
    }
    links = {pair(s.a, s.b) for s in p.stitches}
    pins = locked(p)
    raw = {}
    lengths = {}
    for t, indices in orient.items():
        for j, k in enumerate(indices):
            radii = [0 if v in pins else 10 for v in vertices(p, (t, k))]
            raw[t, k] = lengths[t, j] = length_interval(p.edge((t, k)), *radii)
    counts.update(
        valid=1,
        links=len(links),
        insufficient_panels=int(bool(absent)),
        insufficient_edges=int(not absent and bool(splits)),
        capacity=int(not absent and not splits),
        mapped=int(
            all(t in fixed and sizes[fixed[t]] >= len(r) for t, r in rings.items())
        ),
    )
    for op in ops:
        if op[1] not in inverse or op[2] not in inverse:
            continue
        a, b = inverse[op[1]], inverse[op[2]]
        present = pair(a, b) in links
        bad = floor_error(op, raw[a], raw[b]) > 3.00001
        counts["available"] += 1
        counts["matched"] += int(present)
        counts["available_blocked"] += int(bad)
        counts["matched_blocked"] += int(present and bad)
    counts["addressable"] = int(counts["available"] == len(ops))
    counts["address_pass"] = int(
        counts["addressable"] and not counts["available_blocked"]
    )
    counts["complete"] = int(counts["matched"] == len(links) == len(ops))
    if (
        counts["complete"] != baseline["complete"]
        or counts["matched"] != baseline["matched"]
        or not counts["addressable"] <= counts["mapped"] <= counts["capacity"]
    ):
        raise ValueError("Independent assignment changed")
    if counts["capacity"]:
        for name in STAGES:
            if name == "fixed" and not counts["mapped"]:
                r = {
                    "status": "excluded",
                    "nodes": 0,
                    "witness": [],
                    "reason": "capacity",
                }
            else:
                r = search(
                    rings,
                    sizes,
                    ops,
                    lengths,
                    name != "any",
                    fixed if name == "fixed" else None,
                    LIMIT,
                )
            result["tests"][name] = r
        a, b, c = [result["tests"][x]["status"] for x in STAGES]
        if (a == "excluded" and ("assigned" in (b, c) or counts["address_pass"])) or (
            b == "excluded" and c == "assigned"
        ):
            raise ValueError("Inconsistent reach tests")
    return result


def tables(rows):
    scores = []
    for tag in ("all", "seen", "unseen"):
        group = [r for r in rows if tag in ("all", r["support"])]
        if not group:
            continue
        for arm in group[0]["arms"]:
            cases = [r["arms"][arm] for r in group]
            cnt = {k: sum(z["counts"][k] for z in cases) for k in FLAGS}
            for key in STAGES:
                tally = Counter(z["tests"][key]["status"] for z in cases if z["tests"])
                for status in STATES:
                    cnt[key + "_" + status] = tally[status]
            cnt["changed_panel_only"] = sum(
                z["tests"]["cycle"]["status"] == "assigned"
                and z["tests"]["fixed"]["status"] == "excluded"
                for z in cases
                if z["tests"]
            )
            cnt["order_blocked"] = sum(
                z["tests"]["any"]["status"] == "assigned"
                and z["tests"]["cycle"]["status"] == "excluded"
                for z in cases
                if z["tests"]
            )
            scores.append(dict(support=tag, arm=arm, n=len(cases), **cnt))
    return {"scores.csv": scores}


def run(paired, refs, draw, grade, out, pred, first):
    large = pred is not None
    part = "first" if first else "all"
    if large:
        dm, df = inputs(draw, part, "close_exhausted_prefix")
        gm, gf = inputs(grade, part, "grade_exhausted_prefix")
        root = pred / "first" if first else pred
        seal = read(root / "graded.json")
        if not (
            seal["n"] == (8 if first else 500)
            and gm["draw"] == digest(draw / "protocol.json")
            and dm["inputs"] == digest(pred / "plan.json")
            and seal["protocol"] == digest(root / "grade/protocol.json")
            and read(root / "grade/protocol.json")["reference"] == digest(refs)
        ):
            raise ValueError("Invalid sealed study")
        cases = read(root / "inputs.json")["cases"]
    else:
        dm, df = inputs(draw, "all", "draw_role_amount")
        gm, gf = inputs(grade, "all", "grade_role_amount")
        if not (
            dm["paired"] == digest(paired / "paired.json")
            and gm["source"] == digest(draw / "all/done.json")
        ):
            raise ValueError("Study drift")
    if gm["refs"] != digest(refs) or not out.resolve().is_relative_to(
        Path.home().resolve()
    ):
        raise ValueError("Wrong destination or reference")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "contour_domains",
                    "audit_edge_capacity",
                    "score_rule_recovery",
                    "seam_reach",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "score_coupled_images",
                    "draw_port_stream",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "grade": digest(grade / "protocol.json"),
            "draw": digest(draw / "protocol.json"),
            "paired": digest(paired / "paired.json"),
            "large": large,
            "limit": LIMIT,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "audit_contour_domains")[1]
    files = {}
    rows = []
    start = 1 if large else 113
    for i, ref in enumerate(
        cohort(paired, refs)[start - 1 : start + 7 if first else 500], start
    ):
        name = f"case_{i:03d}.json"
        g = checked(grade, gf, i)
        if pilot and i < start + 8:
            row = checked(out, pilot, i)
            if row["input"] != gf[name]:
                raise ValueError("Changed initial grade")
        else:
            truth = reference(ref)
            arms = {}
            if large:
                if ref["garment_id"] != cases[i - 1]["garment_id"]:
                    raise ValueError("Wrong case")
                j, k = divmod(i - 1, 8)
                key = f"batch_{j * 8 + 1:04d}.json"
                for arm in ARMS:
                    path = root / arm / key
                    f = arm + "_" + key
                    h = read(draw / f)
                    if not (
                        df[f] == digest(draw / f)
                        and h["input"] == digest(path) == seal["batches"][arm][j]
                        and h["source"] == digest(draw / "protocol.json")
                    ):
                        raise ValueError("Changed generation")
                    text = read(path)["texts"][k]
                    item = h["items"][k]
                    for method in ("original", "capacity"):
                        if method in item:
                            z = audit(
                                truth,
                                item[method],
                                "geometry",
                                g[arm]["scores"][method],
                            )
                        elif method == "original":
                            z = audit(truth, text, arm, g[arm]["scores"][method])
                        else:
                            z = arms[arm]
                        arms[arm if method == "original" else arm + "_capacity"] = z
                support = "paired"
            else:
                d = checked(draw, df, i)
                if g["design"] != ref["design_id"] or g["input"] != df[name]:
                    raise ValueError("Wrong image input")
                e = d["entry"]
                text = (
                    compact(e["drafts"][e["owners"]["learned"]]["geometry"])
                    if e["status"] == "ok"
                    else ""
                )
                arms["learned"] = audit(truth, text, "geometry", g["scores"]["learned"])
                support = g["support"]
            row = {
                "source": stamp,
                "rank": i,
                "input": gf[name],
                "support": support,
                "arms": arms,
            }
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        rows.append(row)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--pred", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
