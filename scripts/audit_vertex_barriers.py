"""Locate fixed-map barriers in complete drawings and quantify generation movement tails."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from score_repair_head import ALL, ARMS, groups, original, validate
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import impossible
from summarize_visual_mates import write

from sewable.core.geometry import Arc
from sewable.gen.stitch_program import compact


def offsets(d, proposal):
    moves = []
    shifts = []
    for a, b in zip(d["panels"], proposal["panels"], strict=True):
        before, after = np.array(a["verts"]), np.array(b["verts"])
        if before.shape != after.shape:
            raise ValueError("Changed vertices")
        shift = after - before
        moves.extend(abs(shift).sum(1))
        shifts.append(abs(shift.mean(0)).sum())
    return np.asarray(moves), max(shifts)


def breakdown(ops, pred, blocks, has_arc):
    count = Counter()
    for j, (op, decl) in enumerate(zip(ops, pred, strict=True)):
        if pair(*op[1:3]) != pair(*decl[1:3]):
            raise ValueError("Address mismatch")
        if j not in blocks:
            continue
        count[op[0]] += 1
        count["type_hit"] += int(op[0] == decl[0])
        count["ordered_code_hit"] += int(compact(op) == compact(decl))
        count["arc"] += int(has_arc(op))
    if sum(count[k] for k in ("seam_equal", "gather", "ease")) != len(blocks):
        raise ValueError("Unknown label")
    return count


def summarize(arm, g, tag, mode):
    rows = [r[arm] for r in g if r[arm]]
    x = np.concatenate([r["moves"] for r in rows])
    maxima = np.array([max(r["moves"]) for r in rows])
    c = Counter()
    for r in rows:
        c.update(r["counts"])
    result = dict(
        support=tag,
        n=len(g),
        mode=mode,
        arm=arm,
        valid=len(rows),
        vertices=len(x),
        **{
            k: c[k]
            for k in (
                "complete",
                "exact_complete",
                "matched",
                "blocked",
                "seam_equal",
                "ease",
                "gather",
                "type_hit",
                "ordered_code_hit",
                "arc",
            )
        },
    )
    for q in (50, 90, 95, 99, 100):
        result[f"p{q}_um"] = round(1000 * np.percentile(x, q))
    result["max_centroid_um"] = round(1000 * max(r["shift"] for r in rows))
    for lim in (10, 30, 100):
        result[f"designs_over_{lim}"] = int((maxima > lim + 1e-7).sum())
        result[f"vertices_over_{lim}"] = int((x > lim + 1e-7).sum())
    return result


def run(serial, grade, pred, score, bounded, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    stream, drafts, n = validate(serial, grade, pred)
    seal = read(bounded / "sealed.json")
    if (
        seal["input"] != digest(pred / "sealed.json")
        or seal["code"] != digest(Path(__file__).with_name("project_repair_head.py"))
        or seal["project"] != digest(Path(__file__).with_name("limit_vertex_motion.py"))
    ):
        raise ValueError("Different projection")
    limited = {}
    for a in ARMS:
        path = bounded / (a + ".json")
        if digest(path) != seal["files"][a]:
            raise ValueError("Broken seal")
        limited[a] = read(path)
    out.mkdir(exist_ok=True, parents=True)
    meta = read(score / "protocol.json")
    if (
        meta["source"] != digest(pred / "sealed.json")
        or meta["control"] != digest(grade / "protocol.json")
        or read(bounded / "protocol.json")["sealed"] != digest(bounded / "sealed.json")
    ):
        raise ValueError("Changed inputs")
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "scores": [digest(dest / "protocol.json") for dest in (score, bounded)],
            "helpers": signature(
                (
                    "score_repair_head",
                    "score_stitch_program",
                    "seam_reach",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    table = []
    for mode, root, items in (("base", score, drafts), ("bounded", bounded, limited)):
        records = []
        for i, (d, r) in enumerate(stream[:8] if first else stream, 1):
            path = grade / f"case_{i:03d}.json"
            ctrl = read(path)
            fixed = read(root / f"anchor_{i:03d}.json")
            if (
                fixed["source"] != digest(path)
                or i != fixed["rank"]
                or i != ctrl["rank"]
                or ctrl["unseen"] != fixed["unseen"]
            ):
                raise ValueError("Wrong control")
            rec = {"rank": i, "unseen": fixed["unseen"]}
            for a in ALL:
                v = d if a == "original" else items[a][i - 1]
                t = fixed[a]
                if v["rank"] != i or t["valid"] != int(v["status"] == "ok"):
                    raise ValueError("Wrong drawing")
                rec[a] = None
                if not t["valid"]:
                    continue
                moves, shift = offsets(d["geometry"], v["geometry"])
                if round(1000 * max(moves)) != t["max_vertex_um"] or (
                    mode == "bounded" and (max(moves) > 10.000001 or shift > 1e-6)
                ):
                    raise ValueError("Invalid motion")
                counts = Counter()
                if t["complete"]:
                    p, ops, error = parse_output(
                        compact({**v["geometry"], "relations": r["visual_program"]}),
                        "program",
                    )
                    oracle = original(ctrl)["oracle"]
                    blocks = impossible(p, oracle)
                    if (
                        error
                        or len(blocks) != t["blocked"]
                        or len(oracle) != t["matched"]
                    ):
                        raise ValueError("Changed certificate")
                    counts = breakdown(
                        oracle,
                        ops,
                        blocks,
                        lambda op, p=p: any(
                            isinstance(p.edge(tuple(k)), Arc) for k in op[1:3]
                        ),
                    )
                    counts.update(
                        complete=1,
                        exact_complete=ctrl["legal"]["program"]["raw"]["exact"],
                        matched=len(oracle),
                        blocked=len(blocks),
                    )
                rec[a] = {"moves": moves, "shift": shift, "counts": counts}
            records.append(rec)
        if len(records) != (8 if first else n):
            raise ValueError("Missing designs")
        table.extend(
            summarize(a, g, tag, mode) for tag, g in groups(records) for a in ALL
        )
        print(mode, len(records), flush=True)
    write(out / ("first.csv" if first else "summary.csv"), table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("serial", "grade", "pred", "score", "bounded", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
