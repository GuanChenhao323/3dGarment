"""Measure command transfer and exact regional edit opportunities on fixed candidate lists."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from generate_connected_donors import library, make_reader
from grade_connected_donors import SEALED
from grade_cycle_amounts import OLD as SHAPE
from grade_cycle_messages import check_command
from grade_panel_inventory import SUBSETS
from ordered_drawings import sew_key
from paired_program_peers import archive
from predict_connected_readers import PLAN, READERS, catalog
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

PRED = "2383bad095b144ebb1789dbbbb26ac29d4ae45cbbe64106c2a931407963075f6"
PREVIOUS = "60d4dd07f058d5a5aeb551e7900c76177a0c9698885689674d98170286a62509"
BASE = ("copy", *READERS)
ARMS = (*BASE, "interface", "internal")
FIELDS = (
    "order",
    "kind",
    "roles",
    "full",
    "exact",
    "exact_kind",
    "exact_roles",
    "exact_full",
)


def marked(op):
    return op[:1] if op[0] == "seam_equal" else op[:2]


def cost(a, b, u, v, ports):
    stack = [(u, v)]
    mapped = {}
    used = set()
    errs = [0, 0]
    while stack:
        x, y = stack.pop()
        if x in mapped:
            if mapped[x] != y:
                return None
            continue
        if y in used or a[x][2] != b[y][2]:
            return None
        mapped[x] = y
        used.add(y)
        sx, mx, _, px = a[x]
        sy, my, _, py = b[y]
        stack.append((sx, sy))
        if mx is not None:
            stack.append((mx, my))
            if x < mx and marked(px) != marked(py):
                errs[int(x in ports)] += 1
    if len(mapped) != len(a) or len(used) != len(b):
        raise ValueError("Disconnected map")
    return tuple(errs)


def repairs(parts, goals, ports):
    if len(parts) != 1 or len(goals) != 1:
        raise ValueError("Connected donor required")
    a, b = parts[0], goals[0]
    hist = Counter(z[2] for z in a.values())
    u = min(a, key=lambda x: (hist[a[x][2]], x))
    scores = {cost(a, b, u, v, ports) for v in b if b[v][2] == a[u][2]}
    scores.discard(None)
    if not scores:
        raise ValueError("Missing exact witness")
    return {
        "interface": int(any(i == 0 for i, j in scores)),
        "internal": int(any(j == 0 for i, j in scores)),
        "errors": min(map(sum, scores)),
    }


def hybrids(ops, n):
    source = ops["copy"]
    pred = ops["shape"]
    k = len(source) - n
    if k < 0 or n < 0 or len(pred) != len(source):
        raise ValueError("Interface size")
    return dict(**ops, interface=source[:k] + pred[k:], internal=pred[:k] + source[k:])


def flags(x, y):
    return [int(z >= level) for z in (x, y) for level in range(1, 5)]


def judge(item, pred, history, supplied, ref, bank, pieces):
    rows, lists = catalog(item, bank, pieces)
    if (
        lists != pred["lists"]
        or set(pred["commands"]) != set(READERS)
        or any(len(seq) != len(rows) for seq in pred["commands"].values())
    ):
        raise ValueError("Changed lists")
    target = structure(json.loads(ref["geometry_text"]))
    ann = annotated(target, truth=expected(*reference(ref)))
    goals = {s: rings(ann, s) for s in (True, False)}
    order, exact = sew_key(target), contour_key(*target)
    details = {}
    for j, ((sizes, links, source), n, _) in enumerate(rows):
        data = sizes, links
        ops = {"copy": source, **{k: v[j] for k, v in pred["commands"].items()}}
        for cmd in ops.values():
            check_command(cmd, len(links))
        if (
            len(sizes) != len(target[0])
            or len(links) != len(target[1])
            or sew_key(data) != order
        ):
            continue
        same = contour_key(*data) == exact
        values = {}
        mask = None
        for key, cmd in hybrids(ops, n).items():
            tagged = annotated(data, ops=cmd)
            sewn = match(rings(tagged, True), goals[True])
            full = rings(tagged, False) if same else []
            level = match(full, goals[False]) if same else 0
            if not sewn or (level > 0) != same or level > sewn:
                raise ValueError("Structural disagreement")
            values[key] = [sewn, level]
            if key == "copy" and same:
                if n:
                    ports = {x for a, b, _ in links[-n:] for x in (a, b)}
                    mask = repairs(full, goals[False], ports)
                else:
                    mask = {"interface": int(level >= 3), "internal": 1, "errors": None}
                if n and (mask["errors"] == 0) != (level >= 3):
                    raise ValueError("Role cost")
            if key == "graph" and same:
                expected_flags = [
                    supplied[f"{part}_{k}"]
                    for part in ("sewn", "exact")
                    for k in ("order", "kind", "donor", "full")
                ]
                if flags(sewn, level) != expected_flags:
                    raise ValueError("Graph equivalence")
        if mask and any(
            (values[k][1] >= 3) > mask[k] for k in ("interface", "internal")
        ):
            raise ValueError("Exceeded regional oracle")
        details[j] = {"scores": values, "mask": mask, "cuts": n}
    result = {}
    for name, idx in lists.items():
        hits = [details[j] for j in idx if j in details]
        scores = {}
        for k in ARMS if name == "distance" else BASE:
            a, b = [max((r["scores"][k][c] for r in hits), default=0) for c in (0, 1)]
            scores[k] = dict(zip(FIELDS, flags(a, b), strict=True))
        old = history["image"][name]
        if any(
            scores["copy"][k] != old[t]
            for k, t in zip(
                ("order", "roles", "exact", "exact_roles"),
                ("oriented", "roles", "exact", "exact_roles"),
                strict=True,
            )
        ):
            raise ValueError("Copy mismatch")
        result[name] = scores
    masks = [
        details[j]["mask"]
        for j in lists["distance"]
        if j in details and details[j]["mask"]
    ]
    if history["unseen"] and (
        len(masks) > 1 or any(r["errors"] is None for r in masks)
    ):
        raise ValueError("Unexpected unseen contour")
    return {
        "unseen": history["unseen"],
        "novel": history["novel"],
        "scores": result,
        "masks": masks,
        "details": {str(j): v for j, v in details.items()},
    }


def tables(rows):
    totals = []
    pairs = []
    regions = []
    for sub, n in SUBSETS:
        g = [r for r in rows if sub == "all" or r[sub]]
        if len(g) != n:
            raise ValueError("Changed subset")
        for name, options in g[0]["scores"].items():
            for method in options:
                meta = {"subset": sub, "n": n, "list": name, "method": method}
                z = [r["scores"][name][method] for r in g]
                totals.append({**meta, **{k: sum(v[k] for v in z) for k in FIELDS}})
                for ctrl, arm in [(name, "copy"), ("intact", method)]:
                    if (ctrl, arm) == (name, method) or (
                        ctrl != name and (name == "top" or method not in BASE)
                    ):
                        continue
                    if ctrl == "intact" and name == "intact" and arm == method:
                        continue
                    changes = {}
                    for k in ("roles", "full", "exact_roles", "exact_full"):
                        d = [
                            v[k] - r["scores"][ctrl][arm][k]
                            for v, r in zip(z, g, strict=True)
                        ]
                        for label, delta in (("gain", 1), ("loss", -1)):
                            changes[k + "_" + label] = d.count(delta)
                    pairs.append({**meta, "control": ctrl + "_" + arm, **changes})
        if sub != "all":
            z = [r["masks"][0] for r in g if r["masks"]]
            regions.append(
                {
                    "subset": sub,
                    "n": n,
                    "exact": len(z),
                    "interface": sum(m["interface"] for m in z),
                    "internal": sum(m["internal"] for m in z),
                    "neither": sum(not (m["interface"] or m["internal"]) for m in z),
                    "wrong": sum(m["errors"] for m in z),
                    "one": sum(m["errors"] == 1 for m in z),
                    "two": sum(m["errors"] == 2 for m in z),
                    "more": sum(m["errors"] > 2 for m in z),
                }
            )
    return {
        "reread_counts.csv": totals,
        "reread_pairs.csv": pairs,
        "reread_regions.csv": regions,
    }


def run(paired, refs, root, first, published):
    folders = [
        ("connected_donors", "generate_connected_donors", SEALED),
        ("connected_readers", "predict_connected_readers", PRED),
        ("connected_scores", "grade_connected_donors", PREVIOUS),
        ("shape_scores", "grade_cycle_shape", SHAPE),
    ]
    sources = []
    for folder, script, ident in folders:
        d = root / folder
        meta, idx = inputs(d, "all", script)
        if (
            digest(d / "all/done.json") != ident
            or ("refs" in meta and meta["refs"] != digest(refs))
            or (folder == "connected_readers" and meta["plan"] != digest(PLAN))
        ):
            raise ValueError("Changed inputs")
        sources.append((d, idx))
    path = root / "connected_reread"
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "sources": [h for _, _, h in folders],
        "refs": digest(refs),
        "helpers": signature(
            (
                "grade_connected_donors",
                "predict_connected_readers",
                "generate_connected_donors",
                "grade_cycle_messages",
                "grade_cycle_amounts",
                "grade_panel_inventory",
                "ordered_drawings",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "stitch_topology",
                "paired_program_peers",
            )
        ),
    }
    truth = cohort(paired, refs)
    bank = library(paired)
    pieces = make_reader(bank)

    def one(i, name):
        item, pred, old, given = [checked(d, index, i) for d, index in sources]
        hashes = [index[name] for _, index in sources]
        if (
            pred["input"] != old["input"][1]
            or pred["input"] != hashes[0]
            or old["unseen"] != given["unseen"]
            or old["novel"] != given["novel"]
        ):
            raise ValueError("Source ranks")
        return {
            "input": hashes,
            **judge(
                item,
                pred,
                old,
                given["scores"]["supplied"]["graph"],
                truth[i - 1],
                bank,
                pieces,
            ),
        }

    if published:
        record, out_idx = inputs(path, "all", Path(__file__).stem)
        if record != stamp:
            raise ValueError("Protocol drift")
        rows = []
        for i in range(1, 501):
            row = one(i, f"case_{i:03d}.json")
            saved = checked(path, out_idx, i)
            if any(saved[k] != v for k, v in row.items()):
                raise ValueError("Verdict drift")
            rows.append(row)
        for k, v in tables(rows).items():
            if (
                render(v) != (path / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced connected reader verdicts")
        return
    archive(path, stamp, first, one, tables)
    folder = path / ("first" if first else "all")
    for f in sorted(folder.glob("*.csv")):
        print(f.name, digest(f))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
