"""Separate named vocabulary support from structural decisions left after a reveal."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from boundary_bundles import compile_actions, encode
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from factor_crossings import SOURCE, menu, vectors
from grade_crossing_factors import CHECK, SUBSETS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from scipy.optimize import Bounds, LinearConstraint, milp
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure
from train_interface_swaps import side

FAMILIES = ("mask", "inside", "cross")
REVEAL = ("presence", *FAMILIES)
STATES = ("ok", "missing", "infeasible", "limit", "invalid")


def family(k):
    if len(k) == 1:
        return "mask"
    return "inside" if side(k[0]) == side(k[1]) else "cross"


def reference(g):
    target = structure(g)
    v = encode(
        {
            "panels": sorted(g["panels"], key=lambda p: p["name"]),
            "stitches": [s[:3] for s in g["stitches"]],
        }
    )
    actions = compile_actions(v)
    sizes, links = shape(actions)
    names = dict(zip(sizes, sorted(target[0]), strict=True))
    if {names[k]: n for k, n in sizes.items()} != target[0] or sorted(
        ((names[a], i), (names[b], j), f) for (a, i), (b, j), f in links
    ) != sorted(target[1]):
        raise ValueError("Reference serialization drift")
    return target, v, actions


def inventory(d, z, v, actions, sizes):
    pos = {k: i for i, k in enumerate(d.keys)}
    stats = dict.fromkeys(
        (
            *FAMILIES,
            "absent_key",
            "required",
            "new",
            "top",
            "four",
            "new_top",
            "new_four",
        ),
        0,
    )
    ids = d.offsets[:-1].copy()
    ranks = []
    for k, value in v.items():
        role = family(k)
        stats["required"] += int(role == "cross")
        i = pos.get(k)
        if i is None or value not in d.vocab[i]:
            stats[role] += 1
            stats["absent_key"] += int(i is None)
            continue
        j = d.vocab[i].index(value)
        ids[i] += j
        if role == "cross":
            x = z[d.offsets[i] : d.offsets[i + 1]]
            rank = 1 + int((x > x[j]).sum())
            new = int(j >= sizes[i])
            ranks.append([i, j, rank])
            stats["new"] += new
            stats["top"] += int(rank == 1)
            stats["four"] += int(rank <= 4)
            stats["new_top"] += new * int(rank == 1)
            stats["new_four"] += new * int(rank <= 4)
    stats["available"] = int(not any(stats[k] for k in FAMILIES))
    if stats["available"]:
        plan = d.unpack(ids, *d.costs(z))
        if plan["actions"] != actions:
            raise ValueError("Target replay mismatch")
    return {"stats": stats, "ranks": ranks}


def allowed(d, v, role):
    if role not in REVEAL:
        raise ValueError("Unknown family")
    required = "mask" if role == "presence" else role
    if any(family(k) == required and k not in d.keys for k in v):
        return None
    keep = []
    for i, k in enumerate(d.keys):
        a, b = d.offsets[i : i + 2]
        if family(k) != required:
            keep.extend(range(a, b))
            continue
        want = v.get(k, ())
        if role == "presence":
            keep.extend(range(a + 1, b) if want else [a])
        elif want in d.vocab[i]:
            keep.append(a + d.vocab[i].index(want))
        else:
            return None
    return np.asarray(keep, dtype=int)


def solve(d, costs, v, role, target):
    def stop(state):
        return {"state": state, **dict.fromkeys(CHECK, 0)}

    keep = allowed(d, v, role)
    if keep is None:
        return stop("missing")
    fine, broad = costs
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            fine[keep],
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(d.A[:, keep], d.lo, d.hi),
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
        )
    if sol.status == 1:
        return stop("limit")
    if sol.status == 2:
        return stop("infeasible")
    if not sol.success:
        raise RuntimeError(sol.message)
    ids = keep[np.rint(sol.x) == 1]
    if abs(fine[ids].sum() - sol.fun) > 1e-5:
        raise ValueError("Wrong cost")
    try:
        plan = d.unpack(ids, fine, broad)
    except ValueError as e:
        if str(e) not in ("Too many actions", "Too many open seams"):
            raise
        return stop("invalid")
    for k, options, j in zip(d.keys, d.vocab, plan["picks"], strict=True):
        x = options[j]
        y = v.get(k, ())
        if (role == "presence" and len(k) == 1 and bool(x) != bool(y)) or (
            family(k) == role and x != y
        ):
            raise ValueError("Unpinned value")
    scores = compare(shape(plan["actions"]), target)
    return {"state": "ok", "plan": plan, **{k: scores[k] for k in CHECK}}


def tables(rows):
    counts = []
    tests = []
    for tag, n in SUBSETS.items():
        seq = [r for r in rows if tag in r["tags"]]
        if len(seq) != n:
            raise ValueError("Wrong subset")
        for m in ("original", "open"):
            vals = [r[m]["stats"] for r in seq]
            counts.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    "with_cross": sum(int(bool(t["required"])) for t in vals),
                    "with_new": sum(int(bool(t["new"])) for t in vals),
                    "restored": sum(
                        r[m]["stats"]["available"] - r["original"]["stats"]["available"]
                        for r in seq
                    ),
                    **{k: sum(t[k] for t in vals) for k in vals[0]},
                }
            )
    novel = [r for r in rows if "novel" in r["tags"]]
    for name, seq in (
        ("novel", novel),
        ("connected", [r for r in novel if r["open"]["stats"]["required"]]),
    ):
        for role in ("blind", *REVEAL):
            vals = [r["results"][role] for r in seq]
            diff = [
                t["incidence"] - r["results"]["blind"]["incidence"]
                for r, t in zip(seq, vals, strict=True)
            ]
            tests.append(
                {
                    "support": name,
                    "method": role,
                    "n": len(vals),
                    **{k: sum(int(t["state"] == k) for t in vals) for k in STATES},
                    **{k: sum(t[k] for t in vals) for k in CHECK},
                    "gain": diff.count(1),
                    "loss": diff.count(-1),
                }
            )
    return {
        "crossing_support_inventory.csv": counts,
        "crossing_support_reveal.csv": tests,
    }


def run(root, paired, refs, first, published):
    private(root)
    pred = root / "swap_plans"
    grade = root / "crossing_grade"
    dst = root / "crossing_support"
    a, idx = inputs(pred, "all", "decode_interface_swaps")
    b, ff = inputs(grade, "all", "grade_crossing_factors")
    if (
        digest(pred / "all/done.json") != SOURCE
        or b["sources"][1] != SOURCE
        or b["refs"] != digest(refs)
        or a["paired"] != digest(paired / "paired.json")
        or b["sources"][0] != digest(root / "crossing_plans/all/done.json")
    ):
        raise ValueError("Unpaired runs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **b["helpers"],
            **signature(
                ("grade_crossing_factors", "score_coupled_images", "stitch_topology")
            ),
        },
        "spec": digest(Path("docs/crossing-support.md")),
        "grade": digest(grade / "all/done.json"),
    }
    if published:
        old, files = inputs(dst, "all", Path(__file__).stem)
        if old != stamp:
            raise ValueError("Stale diagnostic")
    truth = cohort(paired, refs)
    small, large, factors = menu(root)
    sizes = np.diff(small.offsets)
    rows = []
    for i in PILOT if first else range(1, 501):
        raw = checked(pred, idx, i)
        scored = checked(grade, ff, i)
        name = f"case_{i:03d}.json"
        if scored["input"][1] != idx[name]:
            raise ValueError("Unpaired prediction")
        target, v, actions = reference(json.loads(truth[i - 1]["geometry_text"]))
        logits = vectors(small, factors, np.array(raw["logits"]["vertical"], float))
        r = {
            "rank": i,
            "input": ff[name],
            "tags": scored["tags"],
            "original": inventory(small, logits["original"], v, actions, sizes),
            "open": inventory(large, logits["open"], v, actions, sizes),
        }
        t, u = r["original"]["stats"], r["open"]["stats"]
        if t["cross"] - u["cross"] != u["new"] or t["available"] > u["available"]:
            raise ValueError("Changed inventory")
        if i in PILOT or "novel" in scored["tags"]:
            base = scored["scores"]["open"]["first"]
            costs = large.costs(logits["open"])
            result = {
                "blind": {
                    "state": ("ok" if base["valid"] else "invalid"),
                    **{k: base[k] for k in CHECK},
                }
            }
            for role in REVEAL:
                res = solve(large, costs, v, role, target)
                if u["available"] and res["state"] in ("missing", "infeasible"):
                    raise ValueError("Lost target witness")
                result[role] = res
            r["results"] = result
        if published and checked(dst, files, i) != {
            **r,
            "source": digest(dst / "protocol.json"),
        }:
            raise ValueError("Changed witness")
        rows.append(r)
    data = {} if first else tables(rows)
    if published:
        for name, items in data.items():
            if (
                not render(items)
                == (dst / "all" / name).read_bytes()
                == (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed aggregate")
        print("Verified reference support and conditional solves")
        return
    seal(dst, stamp, rows, first, data)
    for name in data:
        print(name, digest(dst / "all" / name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
