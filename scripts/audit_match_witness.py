"""Audit panel alignment sensitivity. All estimates are post hoc and leave official scores intact."""

import argparse
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from grade_fragments import checked
from grade_screened import check_new
from match_witness import BUDGET, EPS, blocks, matrices, minimum, regularize, total
from predict_stitch_program import digest, read, record_json
from score_slots import inputs
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual, solve_local
from stitch_topology import contour_key, decoded
from summarize_visual_mates import write

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

KINDS = ("serial", "screen", "parallel")
ALIGN = ("base", "placement")
FIELDS = (
    "valid",
    "exact",
    "complete",
    "both",
    "wrong_flip",
    "all_flips",
    "complete_not_exact",
    "complete_flip_only",
    "complete_collapsed",
    "exact_incomplete",
    "exact_panel_error",
    "exact_edge_error",
    "exact_near",
    "exact_tied",
    "predicted",
    "reference",
    "matched",
    "correct_role",
    "non_equal",
    "correct_non_equal",
    "wrong_side",
    "over_raw",
    "over_equal",
    "over_program",
    "pass_equal",
    "pass_program",
    "changed_assignment",
    "shape_extra_um",
    "placement_saved_um",
)


def evaluate(g, rules, ref):
    rows = {k: dict.fromkeys(FIELDS, 0) for k in ALIGN}
    if g["status"] != "ok":
        return rows, {}
    p, ops, err = parse_output(
        compact({**g["geometry"], "relations": rules["visual_program"]}), "program"
    )
    if err or ops is None:
        raise ValueError("Invalid declarations")
    gt, truth = reference(ref)
    pn, gn, c, d = matrices(p, gt)
    base, alt = regularize(c, d)
    # Assignments are fixed before labels or stitch incidence are compared.
    left, right = decoded(p), decoded(gt)
    exact = contour_key(*left) == contour_key(*right)

    def drop_flip(item):
        return contour_key(item[0], [(a, b, 0) for a, b, f in item[1]])

    same_undirected = drop_flip(left) == drop_flip(right)
    collapsed = contour_key(*left, True) == contour_key(*right, True)
    evidence = {}
    if exact:
        parts = blocks(left, right)
        cost, chosen = minimum(parts, pn, gn, c)
        gap = cost - total(c, base)
        if gap < -EPS:
            raise ValueError("Invalid cost")
        evidence.update(min_extra_mm=max(0.0, gap), witness=chosen)
    lookup = {pair(*t[1:3]): t for t in ops}
    flags = {pair(s.a, s.b): s.flip for s in gt.stitches}
    eq = [["seam_equal", *k] for k in sorted(lookup)]
    shapes = {"raw": p, "equal": solve_local(p, eq), "program": solve_local(p, ops)}
    cache = {}
    for mode, match in zip(ALIGN, (base, alt), strict=True):
        if match in cache:
            rows[mode] = rows[cache[match]].copy()
            evidence[mode] = evidence[cache[match]]
            continue
        cache[match] = mode
        mapping = {"pairs": [(pn[i], gn[j], float(c[i, j])) for i, j in match]}
        graph, info = intent_transfer(p, gt, truth, matching=mapping)
        targets = matched_ops(graph)
        if info["n_declared"] or len(targets) != info["n_gt_match"]:
            raise ValueError("Non-independent transfer")
        complete = len(targets) == len(p.stitches) == len(gt.stitches) > 0
        s = rows[mode]
        s.update(
            valid=1,
            exact=int(exact),
            complete=int(complete),
            both=int(complete and exact),
            complete_not_exact=int(complete and not exact),
            complete_flip_only=int(complete and not exact and same_undirected),
            complete_collapsed=int(complete and not exact and collapsed),
            exact_incomplete=int(exact and not complete),
            predicted=len(ops),
            reference=len(gt.stitches),
            matched=len(targets),
            changed_assignment=int(match != base),
            shape_extra_um=round(1000 * (total(c, match) - total(c, base))),
            placement_saved_um=round(1000 * (total(d, base) - total(d, match))),
        )
        if exact:
            mask = np.ones(c.shape)
            for i, j in match:
                mask[i, j] = 0
            mismatches, _ = minimum(parts, pn, gn, mask)
            s.update(
                exact_panel_error=int(not complete and mismatches > 0),
                exact_edge_error=int(not complete and not mismatches),
                exact_near=int(not complete and gap <= BUDGET + EPS),
                exact_tied=int(not complete and gap <= EPS),
            )
        for rec in info["per_stitch"]:
            if rec["gt"] is not None:
                s["wrong_flip"] += int(
                    flags[pair(*rec["gt"])] != p.stitches[rec["stitch"]].flip
                )
        s["all_flips"] = int(complete and not s["wrong_flip"])
        for t in targets:
            q = lookup[pair(*t[1:3])]
            typed = t[0] != "seam_equal"
            side = tuple(t[1]) == tuple(q[1])
            ok = q[0] == t[0] and (not typed or side)
            s["correct_role"] += int(ok)
            s["non_equal"] += int(typed)
            s["correct_non_equal"] += int(ok and typed)
            s["wrong_side"] += int(typed and t[0] == q[0] and not side)
        for label, pattern in shapes.items():
            s["over_" + label] = sum(int(residual(pattern, op) > 3) for op in targets)
            if label != "raw":
                s["pass_" + label] = int(complete and s["over_" + label] == 0)
        evidence[mode] = {
            "assignment": match,
            "oracle": targets,
            "correspondence": info["per_stitch"],
        }
    return rows, evidence


def validate(rows, source, kind):
    b = rows["base"]
    if kind == "serial":
        scores = source["legal"]["program"]
        for m, method in (
            ("raw", "raw"),
            ("equal", "equal"),
            ("program", "visual_program"),
        ):
            row = scores[method]
            if (
                any(b[k] != row[k] for k in ("valid", "matched", "exact", "complete"))
                or b["over_" + m] != row["over"]
            ):
                raise ValueError("Original scoring changed")
    elif kind == "screen" and b["exact"] != source["mixed"]["exact"]:
        raise ValueError("Changed graph")
    for mode in ALIGN:
        s = rows[mode]
        if (
            s["exact"] != s["exact_incomplete"] + s["both"]
            or s["exact_incomplete"] != s["exact_panel_error"] + s["exact_edge_error"]
            or s["complete"] != s["both"] + s["complete_not_exact"]
        ):
            raise ValueError("Broken partition")


def summarize(rows, kind):
    result = []
    for support in ("total", "seen", "unseen", "exact", "different"):
        part = [
            r
            for r in rows
            if support == "total"
            or (
                support in ("seen", "unseen")
                and r["unseen"] == int(support == "unseen")
            )
            or (
                support in ("exact", "different")
                and r["base"]["valid"]
                and r["base"]["exact"] == int(support == "exact")
            )
        ]
        if not part:
            continue
        for mode in ALIGN:
            t = {k: sum(r[mode][k] for r in part) for k in FIELDS}
            for k in (
                "complete",
                "matched",
                "both",
                "all_flips",
                "pass_equal",
                "pass_program",
            ):
                delta = [r[mode][k] - r["base"][k] for r in part]
                t[k + "_gain"] = sum(x > 0 for x in delta)
                t[k + "_loss"] = sum(x < 0 for x in delta)
            result.append(
                dict(model=kind, support=support, mode=mode, n=len(part), **t)
            )
    return result


def run(
    kind,
    paired,
    refs,
    slots,
    serial,
    serial_grade,
    old,
    screen,
    screen_grade,
    out,
    first,
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, _, unseen = inputs(paired, refs, slots)
    if len(cases) != 500:
        raise ValueError("Development only")
    src = {"slots": digest(slots / "done.json"), "refs": digest(refs), "kind": kind}
    if kind == "serial":
        from replay_t2_sources import read_inputs

        tables, _ = read_inputs("serial", serial, serial_grade, False)
        if (
            read(serial / "protocol.json")["paired"] != digest(paired / "paired.json")
            or read(serial_grade / "protocol.json")["refs"] != src["refs"]
        ):
            raise ValueError("Changed serial images")
        src["grade"] = digest(serial_grade / "protocol.json")
    elif kind == "screen":
        checked(slots, old)
        check_new(old, screen)
        if read(screen_grade / "protocol.json")["pred"] != digest(screen / "done.json"):
            raise ValueError("Changed screen")
        src["grade"] = digest(screen_grade / "protocol.json")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": src,
            "helpers": signature(
                (
                    "match_witness",
                    "grade_fragments",
                    "grade_screened",
                    "score_slots",
                    "replay_t2_sources",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                    "stitch_topology",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "transfer": digest(Path("sewable/eval/sewability.py")),
        },
    )
    results = []
    for i, c in enumerate(cases[:8] if first else cases, 1):
        name = f"case_{i:03d}.json"
        source = None
        if kind == "serial":
            g, r = tables["program"][i - 1]
            source = read(serial_grade / name)
        else:
            if kind == "screen":
                obj = read(screen / name)["mixed"]
                source = read(screen_grade / name)
            else:
                obj = read(slots / "program" / name)
            g, r = obj["draw"], obj["rules"]
        if g["rank"] != i or r["rank"] != i or g["status"] != r["status"]:
            raise ValueError("Rank mismatch")
        path = out / name
        if not path.exists():
            rows, evidence = evaluate(g, r, c)
            record_json(
                path, dict(rank=i, unseen=unseen[i - 1], evidence=evidence, **rows)
            )
        row = read(path)
        if row["rank"] != i or row["unseen"] != unseen[i - 1]:
            raise ValueError("Wrong group")
        validate(row, source, kind)
        row.pop("evidence")
        results.append(row)
        if i % 50 == 0:
            print(kind, i, flush=True)
    table = summarize(results, kind)
    write(out / ("first.csv" if first else "summary.csv"), table)
    print("complete", kind, len(results), len(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=KINDS)
    for k in (
        "paired",
        "refs",
        "slots",
        "serial",
        "serial_grade",
        "old",
        "screen",
        "screen_grade",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
