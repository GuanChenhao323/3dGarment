"""Separate joint completeness changes and per-address coverage on invariant programs."""

import argparse
from pathlib import Path

from choose_garment_modes import solution
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_garment_modes import components
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_contact_tables import kind
from intervene_contact_amount import pattern
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_garment_modes import FITS


def partition(a, b):
    if a["generation_rejected"] or b["generation_rejected"]:
        return "rejected"
    return (
        ("both" if b["complete"] else "only_method")
        if a["complete"]
        else ("only_control" if b["complete"] else "neither")
    )


def role_ok(code, stitch, op):
    if op[0] != "gather":
        return not code
    return bool(code) and stitch[code[1]] == op[1]


def coverage(matrix):
    if not matrix or any(len(v) != len(matrix[0]) for v in matrix):
        raise ValueError("Missing components")
    local = sum(map(any, zip(*matrix, strict=True)))
    global_best = max(map(sum, matrix))
    n = len(matrix[0])
    return {
        "seams": n,
        "whole": global_best,
        "local": local,
        "whole_complete": int(n > 0 and global_best == n),
        "local_complete": int(n > 0 and local == n),
    }


def compare(d, u, b, r):
    e = d["entry"]
    index = {
        pair(a, b): j for j, (a, b, _) in enumerate(e["raw"]["geometry"]["stitches"])
    }
    ops = b["ops"]
    if len(index) != len(ops) or len(ops) != len({pair(*op[1:3]) for op in ops}):
        raise ValueError("Ambiguous program")
    rows = []
    for fit in FITS:
        masks = []
        for m, codes in zip(components(fit), u["pred"][fit]["components"], strict=True):
            draft, step = solution(e, u, m)
            q = (
                restore(pattern(draft), **step["step"])
                if step["status"] == "ok"
                else None
            )
            v = []
            for op in ops:
                k = index[pair(*op[1:3])]
                role = role_ok(codes[k], e["raw"]["geometry"]["stitches"][k], op)
                passed = q is not None and residual(q, op) <= 3
                v.append({"role": role, "length": passed, "joint": role and passed})
            if len(v) - sum(z["length"] for z in v) != r["fixed"][m]["bad"]:
                raise ValueError("Solution changed")
            masks.append(v)
        for tag in ("all", "other_gather"):
            ids = [j for j, t in enumerate(ops) if tag == "all" or kind(t) == tag]
            if not ids:
                raise ValueError("Missing nonmodal gather")
            for metric in ("role", "length", "joint"):
                result = coverage([[row[j][metric] for j in ids] for row in masks])
                rows.append(dict(support=tag, method=fit, metric=metric, **result))
    return rows


def run(draw, pred, bounds, grade, choices, out, first):
    roots = (draw, pred, bounds, grade, choices)
    meta = [read(v / "protocol.json") for v in roots]
    src = [read(v / "all/done.json") for v in roots]
    sources = [digest(v / "all/done.json") for v in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["sources"][::2] != sources[:2]
        or meta[3]["sources"][3] != sources[2]
        or meta[4]["sources"][3] != sources[3]
    ):
        raise ValueError("Archive mismatch")
    for root, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            root / "protocol.json"
        ):
            raise ValueError("Changed input")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": sources,
            "helpers": signature(
                (
                    "grade_mode_choices",
                    "grade_garment_modes",
                    "choose_garment_modes",
                    "grade_contact_tables",
                    "free_boundary_lengths",
                )
            ),
        },
    )
    if not first and read(out / "first/done.json")["source"] != digest(
        out / "protocol.json"
    ):
        raise ValueError("Pilot drift")
    partitions = {}
    grid = {}
    n = 0
    for i in range(113, 501):
        name = f"case_{i:03d}.json"
        r, c = [
            checked(root, s["files"], i)
            for root, s in zip(roots[3:], src[3:], strict=True)
        ]
        h = [s["files"][name] for s in src]
        if (
            r["inputs"][:3:2] != h[:2]
            or r["inputs"][3] != h[2]
            or c["inputs"][3] != h[3]
        ):
            raise ValueError("Drift")
        scores = {**r["scores"], "log": c["scores"]["log"]}
        for a, b in (
            ("shared", "learned"),
            ("shared", "independent"),
            ("log", "shared"),
            ("log", "learned"),
        ):
            x, y = scores[a], scores[b]
            tag = partition(x, y)
            v = partitions.setdefault(
                (a, b, tag),
                {
                    "support": tag,
                    "n": 0,
                    "method": a,
                    "control": b,
                    "t2_method": 0,
                    "t2_control": 0,
                    "gain": 0,
                    "loss": 0,
                    "verified_method": 0,
                    "verified_control": 0,
                },
            )
            v["n"] += 1
            v["t2_method"] += x["t2"]
            v["t2_control"] += y["t2"]
            v["gain"] += int(x["t2"] > y["t2"])
            v["loss"] += int(x["t2"] < y["t2"])
            v["verified_method"] += x["verified"]
            v["verified_control"] += y["verified"]
        if not r["unique"]:
            continue
        n += 1
        d, u, b = [
            checked(root, s["files"], i)
            for root, s in zip(roots[:3], src[:3], strict=True)
        ]
        for v in compare(d, u, b, r):
            key = v["support"], v["method"], v["metric"]
            t = grid.setdefault(
                key, {"support": key[0], "n": 0, "method": key[1], "metric": key[2]}
            )
            t["n"] += 1
            for k, num in v.items():
                if type(num) is int:
                    t[k] = t.get(k, 0) + num
        if first and n == 8:
            break
    if n != (8 if first else 36):
        raise ValueError("Missing exact plans")
    finish(
        out,
        "first" if first else "all",
        {},
        {
            "partition.csv": list(partitions.values()),
            "ceiling.csv": list(grid.values()),
        },
    )
    print("scored", i - 112, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "pred", "bounds", "grade", "choices", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
