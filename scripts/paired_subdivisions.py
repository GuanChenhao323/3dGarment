"""Diagnose paired boundary subdivisions without changing any sewing score."""

import argparse
import json
from pathlib import Path

from anonymous_pattern import supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure

from sewable.gen.train import target_of


def expand(sizes, blocks, spans):
    seams = []
    for a, b, f in spans:
        left = blocks[a[0]][a[1]]
        right = blocks[b[0]][b[1]]
        if f:
            right = right[::-1]
        seams.extend(
            [((a[0], i), (b[0], j), f) for i, j in zip(left, right, strict=True)]
        )
    for p, n in sizes.items():
        ids = [k for g in blocks[p] for k in g]
        if sorted(ids) != list(range(n)) or any(
            (i + 1) % n != j for i, j in zip(ids, ids[1:] + ids[:1], strict=True)
        ):
            raise ValueError("Lost cyclic order")
    return seams


def coarsen(data):
    sizes, seams = data
    mate = {}
    for a, b, f in seams:
        if a == b or a in mate or b in mate:
            raise ValueError("Repeated edge")
        mate[a] = (b, f)
        mate[b] = (a, f)
    blocks = {}
    index = {}
    for p, n in sizes.items():

        def connected(i, p=p, n=n):
            prev = mate.get((p, (i - 1) % n))
            cur = mate.get((p, i))
            if not prev or not cur:
                return False
            (a, x), f = prev
            (b, y), g = cur
            return (
                a == b and a != p and f == g and (x + (-1 if f else 1)) % sizes[a] == y
            )

        starts = [i for i in range(n) if not connected(i)]
        # Preserve fully sewn circular interfaces with no distinguished break.
        if not starts:
            starts = list(range(n))
        groups = []
        for i in range(starts[0], starts[0] + n):
            if i % n in starts:
                groups.append([])
            groups[-1].append(i % n)
            index[p, i % n] = (p, len(groups) - 1)
        blocks[p] = groups
    spans = sorted({(*sorted((index[a], index[b])), int(f)) for a, b, f in seams})
    old = sorted((*sorted((a, b)), int(f)) for a, b, f in seams)
    if old != sorted(expand(sizes, blocks, spans)):
        raise ValueError("Noninvertible pairing")
    return ({p: len(g) for p, g in blocks.items()}, spans), blocks


def keys(data):
    reduced, blocks = coarsen(data)
    return (
        {
            "exact": contour_key(*data),
            "free": contour_key(*data, True),
            "paired": contour_key(*reduced),
            "both": contour_key(*reduced, True),
        },
        reduced,
        blocks,
    )


def inventory(data, labels, reduced, blocks):
    codes = {}
    for (a, b, _), t in zip(data[1], labels, strict=True):
        left, right = sorted((a, b))
        codes[left, right] = (
            (t[0], t[1] ^ (a != left), *t[2:]) if t else ("seam_equal",)
        )
    counts = {
        "seams": len(labels),
        "spans": len(reduced[1]),
        "multiple": 0,
        "mixed": 0,
        "multi_edges": 0,
    }
    for a, b, f in reduced[1]:
        p, q = blocks[a[0]][a[1]], blocks[b[0]][b[1]]
        if len(p) == 1:
            continue
        rules = {
            codes[(a[0], i), (b[0], j)]
            for i, j in zip(p, q[::-1] if f else q, strict=True)
        }
        counts["multiple"] += 1
        counts["mixed"] += int(len(rules) > 1)
        counts["multi_edges"] += len(p)
    return counts, [codes[a, b] for a, b, _ in expand(data[0], blocks, reduced[1])]


def summarize(rows):
    table = []
    for tag, g in groups(rows):
        for label in ("all", "other", "remaining"):
            sub = [
                r
                for r in g
                if label == "all" or (r["population"] == "other") == (label == "other")
            ]
            if not sub:
                continue
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "subset": label,
                    "cases": len(sub),
                    **{k: sum(x["counts"][k] for x in sub) for k in sub[0]["counts"]},
                }
            )
    return {"summary.csv": table}


def run(paired, draw, grade, out, first):
    dm, df = inputs(draw, "all", "draw_panel_vectors")
    gm, gf = inputs(grade, "all", "grade_panel_vectors")
    src = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or dm["paired"] != digest(paired / "paired.json")
        or digest(src) != read(paired / "paired.json")["val"]["program"]["sha256"]
        or gm["pred"] != digest(draw / "protocol.json")
    ):
        raise ValueError("Unpaired")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    (
                        "anonymous_pattern",
                        "stitch_topology",
                        "audit_stitch_novelty",
                        "draw_panel_vectors",
                        "grade_panel_vectors",
                    )
                ),
            },
            "draw": digest(draw / "all/done.json"),
            "grade": digest(grade / "all/done.json"),
            "val": digest(src),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, r in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        v = checked(draw, df, i)
        old = checked(grade, gf, i)
        if r["split"] != "val" or old["input"] != df[f.name]:
            raise ValueError("Wrong case")
        anon, _, _, _, _, order, codes = supervision(json.loads(target_of(r)))
        data = structure(anon)
        ref, reduced, blocks = keys(data)
        labels = [codes[j] for j in order]
        counts, canonical = inventory(data, labels, reduced, blocks)
        d = v["drafts"]["late"]["drawing"]
        valid = int(d["status"] == "ok")
        pred, segments, other = (
            keys(structure(d["geometry"])) if valid else ({}, None, None)
        )
        match = {m: int(pred.get(m) == value) for m, value in ref.items()}
        if (
            match["exact"] > min(match["paired"], match["free"])
            or max(match["paired"], match["free"]) > match["both"]
        ):
            raise ValueError("Not invariant")
        counts.update(
            match,
            valid=valid,
            new=match["both"] - match["free"],
            count_only=int(
                match["both"]
                and not match["free"]
                and len(data[1]) != len(d["geometry"]["stitches"])
            ),
            pred_seams=len(d["geometry"]["stitches"]) if valid else 0,
            pred_spans=len(segments[1]) if valid else 0,
        )
        row = {
            "rank": i,
            "source": stamp,
            "input": df[f.name],
            "base": gf[f.name],
            "unseen": old["unseen"],
            "population": old["population"],
            "counts": counts,
        }
        record_json(
            f,
            json.loads(
                json.dumps(
                    {
                        **row,
                        "reference": [blocks, reduced[1], canonical],
                        "predicted": [other, segments[1] if valid else None],
                    }
                )
            ),
        )
        rows.append(row)
        files[f.name] = digest(f)
        if first and i == 8:
            break
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing cases")
    finish(out, "first" if first else "all", files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "draw", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
