"""Hold the original learned seam mapping fixed to separate proposals from closure."""

import argparse
from pathlib import Path

from audit_role_amount import prediction
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_garment_modes import BASE, choices, components
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_contact_tables import kind
from grade_garment_modes import ARMS
from intervene_contact_amount import pattern
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_garment_modes import FITS


def hits(z, op, side, length):
    v = prediction(z, side, op, length)
    if side is None:
        return int(not z), int(not z)
    role = v["role"] == "correct"
    return int(role), int(role and v["mm"] <= 3)


def assess(e, g, u, ref):
    if e["status"] != "ok":
        return []
    key = e["owners"]["learned"]
    d = e["drafts"][key]["geometry"]
    anchor = g["proof"][key]["initial"]
    truth = {pair(*op[1:3]): op for op in anchor["ops"]}
    gt, graph = reference(ref)
    rules = {**{m: e["rules"][m] for m in BASE}, **choices(u["pred"])}
    cache = {}
    solved = {}
    for m in ARMS:
        owner = u["owners"].get(m, m)
        if owner not in cache:
            if owner in BASE:
                k = e["owners"][owner]
                draft, ev = e["drafts"][k], e["steps"][k]
            else:
                r = u["entries"][owner]
                draft, ev = r["draft"], r["step"]
            cache[owner] = (
                restore(pattern(draft), **ev["step"]) if ev["status"] == "ok" else None
            )
        solved[m] = cache[owner]
    records = []
    for c in anchor["correspondence"]:
        if c["gt"] is None:
            continue
        j = c["stitch"]
        a, b, _ = d["stitches"][j]
        op = truth[pair(a, b)]
        side = length = None
        if op[0] == "gather":
            side = [a, b].index(op[1])
            donor = tuple(c["gt"][side])
            t = graph.seam_relation_for_stitch(*map(tuple, c["gt"]))
            if (
                t.type != "gather"
                or tuple(t.args["a"]) != donor
                or abs(t.args["r"] - op[3]) > 1e-8
            ):
                raise ValueError("Wrong transfer")
            length = gt.edge(donor).length()
        codes = {m: hits(v[j], op, side, length) for m, v in rules.items()}
        done = {
            m: int(p is not None and residual(p, op) <= 3) for m, p in solved.items()
        }
        records.append({"j": j, "kind": kind(op), "codes": codes, "post": done})
    if (
        len(records) != g["scores"]["learned"]["matched"]
        or sum(1 - v["post"]["learned"] for v in records)
        != g["scores"]["learned"]["over"]
    ):
        raise ValueError("Baseline drift")
    return records


def ceilings(rows, names):
    matrix = [[r["codes"][m][1] for m in names] for r in rows]
    if not matrix:
        return 0, 0
    return max(map(sum, zip(*matrix, strict=True))), sum(map(max, matrix))


def tables(rows):
    summary = []
    coverage = []
    for label in ("all", "other_gather", "modal", "seam_equal", "ease"):
        per = [[v for v in r["records"] if label in ("all", v["kind"])] for r in rows]
        seq = [v for z in per for v in z]
        base = {
            "support": label,
            "n": len(rows),
            "designs": sum(bool(z) for z in per),
            "matched": len(seq),
        }
        for m in ARMS:
            summary.append(
                dict(
                    **base,
                    method=m,
                    roles=sum(v["codes"][m][0] for v in seq),
                    hits=sum(v["codes"][m][1] for v in seq),
                    post=sum(v["post"][m] for v in seq),
                    all_hits=sum(
                        bool(z) and all(v["codes"][m][1] for v in z) for z in per
                    ),
                    all_post=sum(bool(z) and all(v["post"][m] for v in z) for z in per),
                    repaired=sum(v["post"][m] > v["post"]["learned"] for v in seq),
                    introduced=sum(v["post"][m] < v["post"]["learned"] for v in seq),
                )
            )
        for m in FITS:
            values = [ceilings(z, components(m)) for z in per]
            coverage.append(
                dict(
                    **base,
                    method=m,
                    whole=sum(a for a, _ in values),
                    per_seam=sum(b for _, b in values),
                    whole_all=sum(
                        0 < len(z) == a for z, (a, _) in zip(per, values, strict=True)
                    ),
                    per_seam_all=sum(
                        0 < len(z) == b for z, (_, b) in zip(per, values, strict=True)
                    ),
                )
            )
    return {"fixed.csv": summary, "capacity.csv": coverage}


def run(paired, refs, draw, graded, pred, out, first):
    roots = draw, graded, pred
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[1]["source"] == meta[2]["source"] == hashes[0]
        or meta[1]["refs"] != digest(refs)
        or meta[0]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Cohort drift")
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Stale inputs")
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "grade_garment_modes",
                    "draw_garment_modes",
                    "audit_role_amount",
                    "grade_contact_tables",
                    "free_boundary_lengths",
                    "repair_rectangular_panels",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    rows = []
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, g, u = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        if (
            not g["input"] == u["input"] == src[0]["files"][name]
            or g["design"] != cases[i - 1]["design_id"]
        ):
            raise ValueError("Unpaired inputs")
        if not first and i <= 120:
            row = checked(out, pilot["files"], i)
        else:
            row = {
                "rank": i,
                "design": g["design"],
                "source": stamp,
                "records": assess(d["entry"], g, u, cases[i - 1]),
            }
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
