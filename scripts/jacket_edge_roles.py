"""Distinguish free-edge subdivision, stitch selection and pairing on sealed results."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from decode_jacket_headers import ARMS, folder
from direct_gather_mode import finish
from draw_port_stream import checked
from external_8b_capacity import GRADES, archived, population
from grade_external_8b import truth
from grade_jacket_headers import streams
from guard_cut_geometry import failures
from measure_external_fronts import unsigned
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, decoded

from sewable.core.pattern import Pattern
from sewable.eval.metrics import match_edges, match_panels


def gaps(graph):
    return contour_key(*unsigned(graph), collapse=True)


def classify(refs, mapped, used, pairs):
    """Each reference stitch gets one reason under the frozen geometric assignment."""
    counts = Counter(
        dict.fromkeys(("missing", "unselected", "wrong_pair", "correct"), 0)
    )
    for a, b in refs:
        if a not in mapped or b not in mapped:
            counts["missing"] += 1
        elif a not in used or b not in used:
            counts["unselected"] += 1
        elif frozenset((a, b)) not in pairs:
            counts["wrong_pair"] += 1
        else:
            counts["correct"] += 1
    return dict(
        **counts,
        all_mapped=int(not counts["missing"]),
        all_selected=int(not counts["missing"] and not counts["unselected"]),
    )


def measure(p, g, old):
    if not old["scored"] or len(p.panels) != 3 or len(p.stitches) != 4:
        raise ValueError("Requires two correct counts")
    lookup = {}
    for a, b, _ in match_panels(p, g)["pairs"]:
        lookup.update(
            {(a, i): (b, j) for i, j in match_edges(p.panels[a], g.panels[b]).items()}
        )
    used = {lookup[a] for s in p.stitches for a in (s.a, s.b) if a in lookup}
    pairs = {
        frozenset((lookup[s.a], lookup[s.b]))
        for s in p.stitches
        if s.a in lookup and s.b in lookup
    }
    row = classify([(s.a, s.b) for s in g.stitches], set(lookup.values()), used, pairs)
    row["gaps"] = int(gaps(decoded(p)) == gaps(decoded(g)))
    row["order"] = old["order"]
    if (
        row["correct"] != old["matched"]
        or not old["exact"] <= row["gaps"] <= row["order"]
    ):
        raise ValueError("Score drift")
    return row


def training(d, files, targets):
    counts = Counter()
    sources = 0
    for j in range(1, 656):
        row = checked(d / "surgery", files, j)
        if not row["clean"]:
            continue
        ok = False
        for x in row["trials"]:
            if x["state"] != "ok" or not x["directed"]:
                continue
            p = Pattern.from_json(x["drawing"])
            if failures(p) or any(residual(p, o) > 3 for o in x["operations"]):
                raise ValueError("Changed edit")
            counts[gaps(decoded(p))] += 1
            ok = True
        sources += int(ok)
    return {
        "support": "source_clean",
        "edits": sum(counts.values()),
        "sources": sources,
        "unique_gaps": len(counts),
        "target_gaps": len(set(targets)),
        "matches": sum(n for k, n in counts.items() if k in targets),
        "covered": sum(t in counts for t in targets),
        "targets": len(targets),
    }


def run(root, pred, grade, first):
    d = folder(root)
    out = d / "roles"
    _, files = inputs(d / "surgery", "all", "measure_panel_surgery")
    _, prior = inputs(d / "grade", "all", "grade_jacket_headers")
    cases, data = streams(root)
    external, pf = population(pred)
    _, tf = archived(grade, GRADES)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "surgery": digest(d / "surgery/all/done.json"),
            "grade": digest(d / "grade/all/done.json"),
            "references": GRADES,
            "helpers": signature(
                (
                    "measure_panel_surgery",
                    "grade_jacket_headers",
                    "decode_jacket_headers",
                    "grade_external_8b",
                    "measure_external_fronts",
                    "score_stitch_program",
                    "stitch_topology",
                    "guard_cut_geometry",
                    "solve_local_seam_graph",
                )
            ),
            "modules": {"eval/metrics": digest(Path("sewable/eval/metrics.py"))},
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "jacket_edge_roles")[1]
    rows = []
    saved = {}
    targets = []
    for j, c in enumerate(cases[: 8 if first else 16], 1):
        i = c["rank"]
        g = truth(external[i - 1], pf, grade, tf, i)
        targets.append(gaps(decoded(g)))
        old = checked(d / "grade", prior, j)
        if i != old["external"] or len(g.stitches) != 4:
            raise ValueError("Wrong roster")
        row = {"source": h, "rank": j, "external": i, "results": {}}
        for arm in ARMS:
            method = arm + "_both"
            p, _, _ = parse_output(data[j - 1][method]["text"], arm)
            row["results"][method] = measure(p, g, old["results"][method + "_raw"])
        name = f"case_{j:03d}.json"
        if pilot and j <= 8 and checked(out, pilot, j) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    tables = {
        "scores.csv": [
            dict(
                support="all",
                method=k,
                n=len(rows),
                joins=4 * len(rows),
                **{f: sum(r["results"][k][f] for r in rows) for f in example},
            )
            for k, example in rows[0]["results"].items()
        ]
    }
    if not first:
        tables["training.csv"] = [training(d, files, targets)]
    finish(out, "first" if first else "all", saved, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pred", "grade"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
