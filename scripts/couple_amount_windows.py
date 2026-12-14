"""Count attainable simultaneous requests before spending additional solver calls."""

import argparse
from pathlib import Path

from audit_amount_windows import invariant
from direct_gather_mode import finish
from draw_amount_quantiles import LISTS, permutation
from draw_port_stream import checked
from grade_amount_quantiles import BASE, best, check_menu, pinned
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature


def expand(choices):
    if not 1 <= len(choices) <= 5 or sorted(choices) != choices:
        raise ValueError("Invalid ordered menu")
    return [choices[(2 * k + 1) * len(choices) // 10] for k in range(5)]


def compare(item, u, w):
    j, side, op, length = item
    c = u["rules"][BASE][j]
    role = bool(c) and c[1] == side
    values = {}
    for group in ("aligned", "shuffled"):
        names = LISTS[group]
        values["quantiles_" + group] = (
            [u["rules"][names[k]][j][2] for k in (1, 2, 0, 3, 4)] if role else []
        )
    grid = expand(w["proposals"][j]["windows"]["5"]) if role else []
    values["windows_aligned"] = grid
    order = [(0, 1, 3, 4)[k] for k in permutation(u["rank"], j)]
    order.insert(2, 2)
    values["windows_shuffled"] = [grid[k] for k in order] if role else []
    for k in ("quantiles", "windows"):
        seq = values[k + "_aligned"]
        if seq != sorted(seq) or values[k + "_shuffled"] != (
            [seq[t] for t in order] if role else []
        ):
            raise ValueError("Permutation mismatch")
    return {
        k: [int(length * abs(1 / r - 1 / op[3]) <= 3) for r in seq] if role else [0] * 5
        for k, seq in values.items()
    }


def measure(items, u, w):
    if not items:
        return {}
    rows = [compare(v, u, w) for v in items]
    out = {}
    for k in rows[0]:
        mat = list(zip(*(v[k] for v in rows), strict=True))
        hits, local, full, possible = best(mat)
        out[k] = {
            "seams": len(items),
            "whole": hits,
            "local": local,
            "full": full,
            "possible": possible,
            "common": [int(all(z)) for z in mat],
        }
    return out


def inspect(e, g, b, u, w, ref):
    result = {"pinned": {}, "invariant": {}, "complete": {}}
    if e["status"] != "ok":
        return result
    check_menu(e, u)
    truth = reference(ref)
    result["pinned"] = measure(pinned(e, g, truth), u, w)
    if g["scores"][BASE]["complete"]:
        result["complete"] = result["pinned"]
    if b["signed"] and b["gathers"] == "other" and not b["ambiguous"]:
        result["invariant"] = measure(invariant(e, b, ref, truth), u, w)
    return result


def tables(rows):
    out = []
    for tag in ("pinned", "complete", "invariant"):
        seq = [z[tag] for z in rows if z[tag]]
        if not seq:
            continue
        for m in seq[0]:
            control = "quantiles_aligned"
            out.append(
                dict(
                    support=tag,
                    designs=len(seq),
                    method=m,
                    **{
                        k: sum(r[m][k] for r in seq)
                        for k in ("seams", "whole", "local", "full", "possible")
                    },
                    gain=sum(r[m]["full"] > r[control]["full"] for r in seq),
                    loss=sum(r[m]["full"] < r[control]["full"] for r in seq),
                    **{
                        f"slot_{i}": sum(r[m]["common"][i] for r in seq)
                        for i in range(5)
                    },
                )
            )
    return {"coupling.csv": out}


def run(paired, refs, draw, graded, pred, bounds, windows, out, first):
    roots = draw, graded, pred, bounds, windows
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[1]["source"] == meta[2]["source"] == hashes[0]
        or meta[3]["sources"][:2] != hashes[:2]
        or meta[4]["sources"] != hashes[:3:2]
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
                    "grade_amount_quantiles",
                    "audit_contour_orbits",
                    "audit_amount_windows",
                    "cover_amount_windows",
                    "draw_amount_quantiles",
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
        d, g, u, b, w = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        if (
            not g["input"] == u["input"] == src[0]["files"][name]
            or w["inputs"] != [src[j]["files"][name] for j in (0, 2)]
            or b["design"] != g["design"]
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
                **inspect(d["entry"], g, b, u, w, cases[i - 1]),
            }
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "pred", "bounds", "windows", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
