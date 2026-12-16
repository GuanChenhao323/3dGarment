"""Check layouts, addresses and geometric agreement after the sealed count intervention."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs as verify
from decode_jacket_headers import (
    ARMS,
    MODES,
    ORIGINAL,
    RAW,
    collect,
    folder,
    panel_cases,
)
from decode_paired_development import BATCH
from direct_gather_mode import finish
from draw_port_stream import checked
from external_8b_capacity import GRADES, archived, population
from grade_external_8b import drawings, score, truth
from measure_external_fronts import jacket, key
from paired_controls import freeze
from predict_stitch_program import batches, digest, read, record_json
from project_stitch_addresses import draw
from seam_fragments import signature
from stitch_prefix import MATCH
from stitch_topology import decoded

from sewable.gen.stitch_program import compact


def adjacency(graph):
    """A three-panel jacket with two seams to each front and no self seams."""
    sizes, joins = graph
    pairs = Counter(tuple(sorted((a[0], b[0]))) for a, b, _ in joins)
    return (
        len(sizes) == 3
        and sorted(pairs.values()) == [2, 2]
        and all(a != b for a, b in pairs)
    )


def sewn(graph):
    """Retain cyclic order and partners of sewn edges while skipping unstitched edges."""
    sizes, joins = graph
    used = defaultdict(set)
    for a, b, _ in joins:
        for n, i in (a, b):
            used[n].add(i)
    if set(used) != set(sizes):
        return None
    index = {
        (n, i): (n, k) for n, edges in used.items() for k, i in enumerate(sorted(edges))
    }
    return key(
        (
            {n: len(s) for n, s in used.items()},
            [(index[a], index[b], 0) for a, b, _ in joins],
        )
    )


def streams(root):
    src = folder(root)
    m = read(src / "protocol.json")
    sealed = read(src / "decoded.json")
    if (
        m["code"] != digest(Path(__file__).with_name("decode_jacket_headers.py"))
        or m["helpers"] != signature(m["helpers"])
        or m["plan"] != digest(root / "plan.json")
        or m["plan"] != ORIGINAL
        or digest(root / "decoded.json") != RAW
        or read(root / "plan.json")["inputs"] != digest(root / "inputs.json")
        or sealed["source"] != digest(src / "protocol.json")
    ):
        raise ValueError("Wrong decoder")
    cases = panel_cases(read(root / "inputs.json"))
    groups = list(batches(cases, BATCH))
    rows = [{} for _ in cases]
    hashes = {}
    for arm in ARMS:
        items, files = collect(root, groups, arm)
        hashes.update(files)
        base = read(root / "decoded.json")["batches"][arm]
        for j, c in enumerate(cases):
            i = c["rank"]
            b, pos = divmod(i - 1, BATCH)
            path = root / arm / f"batch_{b * BATCH + 1:04d}.json"
            if digest(path) != base[b]:
                raise ValueError("Unsealed baseline")
            prior = read(path)["raw"][pos]
            for k, mode in enumerate(MODES):
                slot, within = divmod(j, BATCH)
                rec = items[len(MODES) * slot + k]
                if rec["ranks"][within] != i or rec["mode"] != mode:
                    raise ValueError("Shuffled treatment")
                raw = rec["raw"][within]
                rows[j][arm + "_" + mode] = {
                    "arm": arm,
                    "mode": mode,
                    "text": rec["texts"][within],
                    "raw": raw,
                    "status": rec["diagnostics"][within],
                    "audit": rec["audit"][within],
                    "same_original": int(prior == raw),
                }
    if hashes != sealed["files"]:
        raise ValueError("Incomplete decode")
    return cases, rows


def project(study, root):
    src = folder(root)
    out = src / "project"
    config, lookup = freeze(study)
    if config != read(root / "plan.json")["controls"]:
        raise ValueError("Wrong procedure table")
    cases, rows = streams(root)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(src / "decoded.json"),
            "helpers": signature(
                (
                    "decode_jacket_headers",
                    "project_stitch_addresses",
                    "paired_controls",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    saved = {}
    for j, (case, values) in enumerate(zip(cases, rows, strict=True), 1):
        obj = {k: draw(x["text"], x["arm"], lookup) for k, x in values.items()}
        name = f"case_{j:03d}.json"
        record_json(
            out / name,
            json.loads(
                compact(
                    {"drawings": obj, "source": h, "rank": j, "external": case["rank"]}
                )
            ),
        )
        saved[name] = digest(out / name)
    finish(out, "all", saved)


def outcomes(x, item, g):
    header = MATCH["head"].match(x["raw"])
    a, b = map(int, header.groups()) if header else (0, 0)
    stat = x["status"]
    z = {
        "three": int(a == 3),
        "four": int(b == 4),
        "both": int(a == 3 and b == 4),
        "dead": int(stat["dead_end"]),
        "truncated": int(not stat["complete"] and not stat["dead_end"]),
        "prior_same": x["same_original"],
        "audit_panel": int("panels" in x["audit"]),
        "panel_top3": int(x["audit"].get("panels", {}).get("rank", 99) <= 3),
    }
    trial = drawings(x["text"], x["arm"], item)
    metrics = {}
    expected = decoded(g)
    for name, entry in trial.items():
        _, p, _ = entry
        r = score(entry, g)
        r.update(adjacent=0, order=0, edge_counts=0, stitch_count=0)
        if p is not None:
            graph = decoded(p)
            if (len(p.panels), len(p.stitches)) != (a, b):
                raise ValueError("Counts changed")
            r.update(
                adjacent=int(adjacency(graph)),
                order=int(sewn(graph) == sewn(expected)),
                edge_counts=int(
                    sorted(graph[0].values()) == sorted(expected[0].values())
                ),
                stitch_count=int(b == 4),
            )
            if not r["exact"] <= r["order"] <= r["adjacent"] <= r["stitch_count"] or (
                a == 3 and r["complete"] > r["adjacent"]
            ):
                raise ValueError("Impossible correspondence")
        metrics[name] = dict(**r, **z)
    return metrics


def tables(rows):
    scores = []
    pairs = []
    data = [r["results"] for r in rows]
    for k in data[0]:
        summ = {f: sum(r[k][f] for r in data) for f in data[0][k]}
        for f, value in summ.items():
            if f.endswith("_ppm") or f == "motion_um":
                summ[f] = round(value / len(data))
        summ["cd_um"] = round(summ["cd_um"] / summ["scored"]) if summ["scored"] else ""
        scores.append(dict(support="all", method=k, n=len(data), **summ))
    for arm in ARMS:
        for l, r in (("panels", "free"), ("both", "panels"), ("both", "free")):
            a = arm + "_" + l + "_raw"
            b = arm + "_" + r + "_raw"
            for metric in (
                "scored",
                "adjacent",
                "order",
                "exact",
                "complete",
                "high_complete",
                "cut",
                "iou_ppm",
                "f1_ppm",
            ):
                delta = np.array([v[a][metric] - v[b][metric] for v in data])
                scale = 1 if metric.endswith("_ppm") else 1000000
                pairs.append(
                    {
                        "support": "all",
                        "method": a,
                        "control": b,
                        "metric": metric,
                        "n": len(data),
                        "higher": int(sum(delta > 0)),
                        "lower": int(sum(delta < 0)),
                        "tied": int(sum(delta == 0)),
                        "ppm": round(scale * delta.mean()),
                    }
                )
    return {"scores.csv": scores, "pairs.csv": pairs}


def evaluate(root, pred, grade, first):
    src = folder(root)
    meta, files = verify(src / "project", "all", "grade_jacket_headers")
    if meta["source"] != digest(src / "decoded.json"):
        raise ValueError("Other projections")
    cases, data = streams(root)
    external, pf = population(pred)
    _, gf = archived(grade, GRADES)
    out = src / "grade"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "project": digest(src / "project/all/done.json"),
            "references": GRADES,
            "helpers": signature(
                (
                    "decode_jacket_headers",
                    "grade_external_8b",
                    "grade_external_fronts",
                    "measure_external_fronts",
                    "stitch_topology",
                    "guard_cut_geometry",
                    "assignment_envelope",
                    "compare_external_fronts",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else verify(out, "first", "grade_jacket_headers")[1]
    saved = {}
    rows = []
    for j, c in enumerate(cases[: BATCH if first else len(cases)], 1):
        i = c["rank"]
        target = truth(external[i - 1], pf, grade, gf, i)
        if not jacket(target) or not adjacency(decoded(target)):
            raise ValueError("Unexpected source")
        rec = checked(src / "project", files, j)
        if rec["external"] != i:
            raise ValueError("Roster drift")
        results = {}
        for k, x in data[j - 1].items():
            metrics = outcomes(x, rec["drawings"][k], target)
            results.update({k + "_" + n: v for n, v in metrics.items()})
        name = f"case_{j:03d}.json"
        obj = json.loads(
            compact(
                {
                    "rank": j,
                    "source": h,
                    "external": i,
                    "input": files[name],
                    "results": results,
                }
            )
        )
        if pilot and j <= BATCH and checked(out, pilot, j) != obj:
            raise ValueError("Pilot drift")
        record_json(out / name, obj)
        saved[name] = digest(out / name)
        rows.append(obj)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--study", type=Path)
    p.add_argument("--pred", type=Path)
    p.add_argument("--grade", type=Path)
    p.add_argument("--first", action="store_true")
    args = p.parse_args()
    if args.study and not args.pred and not args.grade and not args.first:
        project(args.study, args.root)
    elif args.grade and args.pred and not args.study:
        evaluate(args.root, args.pred, args.grade, args.first)
    else:
        p.error("Separate projection and evaluation runs required")
