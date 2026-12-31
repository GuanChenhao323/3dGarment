"""Test shared corrections at fixed generated addresses against independent sewing instructions."""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from predict_stitch_program import digest, read
from score_rule_recovery import agreement, pair
from seam_fragments import signature

from experiments.structure import gather_call_bound as native
from experiments.structure import trace_role_amounts as trace

prev = trace.prev
store = trace.store
STUDY = "gather_relative_shift"
SPEC = Path("docs/gather-relative-shift.md")
ARCHIVES = {
    **trace.ARCHIVES,
    trace.STUDY: "90855bf274a508b934cbf38eec9000ddd90f207497e568cf7eafe466d38c1136",
}
SCOPES = ("independent", "pair", "component", "garment", "call")
MODES = ("absolute", "add", "scale")


def interval(p, r, y, mode):
    p = Fraction(str(p))
    a, b = native.src.interval(r, y)
    if mode == "absolute":
        return a, b
    if mode == "add":
        return a - p, b - p
    if mode == "scale":
        return a / p, b / p
    raise ValueError(mode)


def minimum(intervals):
    end = None
    result = 0
    for a, b in sorted(intervals, key=lambda t: t[1]):
        if a > b:
            return None
        if end is None or a > end:
            result += 1
            end = b
    return result


def components(rows):
    root = {}

    def rep(k):
        while root.setdefault(k, k) != k:
            k = root[k]
        return k

    for r in rows:
        a, b = map(rep, r["pair"])
        root[max(a, b)] = min(a, b)
    return [rep(r["pair"][0]) for r in rows]


def evaluate(rows, scope):
    groups = defaultdict(list)
    for r in rows:
        groups[r[scope]].append(r)
    counts = {
        "variables": len(groups),
        "active": 0,
        "needed": 0,
        "multiple": 0,
        "empty": 0,
        "distinct": 0,
        "same_path": 0,
        "different_paths": 0,
    }
    for mode in MODES:
        counts[mode] = 1
    for members in groups.values():
        if not any(r["miss"] for r in members):
            continue
        counts["active"] += 1
        for mode in MODES:
            n = minimum([interval(r["p"], r["r"], r["y"], mode) for r in members])
            counts[mode] &= int(n == 1)
            if mode == "scale":
                counts["empty"] += int(n is None)
                counts["multiple"] += int(n is not None and n > 1)
                counts["needed"] += n or 0
            elif mode == "absolute" and n is not None and n > 1:
                counts["distinct"] += int(len({r["coefficients"] for r in members}) > 1)
                paths = {r["leaf"] for r in members}
                counts["same_path"] += int(None not in paths and len(paths) == 1)
                counts["different_paths"] += int(len(paths - {None}) > 1)
    return counts


def origins(shard, ref):
    sources = native.trace(shard, ref)
    pattern = native.audit.Pattern.from_json(shard["pattern"])
    graph = native.audit.ConstraintGraph.from_json(shard["constraints"])
    seen = set()
    names = {k: native.audit._safe_name(k, seen) for k in pattern.panels}
    for s in pattern.stitches:
        c = graph.seam_relation_for_stitch(s.a, s.b)
        if c.type != "gather":
            continue
        a, b = [(names[c.args[k][0]], c.args[k][1]) for k in ("a", "b")]
        m = c.meta
        u, v = m["ruffle"]
        t = u / v * m.get("program_factor", 1)
        if min(u, v) <= 0 or abs(max(t, 1 / t) - c.args["r"]) > 1e-6:
            raise ValueError("Coefficient mismatch")
        sources[pair(a, b)]["coefficients"] = (u, v, m.get("program_factor", 1))
    return sources


def process(items, sig, ref, shard, s, bank):
    h, d, v, hist, _, trial, grade, tracked = items
    if tracked["input"] != {k: sig[k] for k in trace.ARCHIVES} or bool(
        tracked["included"]
    ) != bool(grade["gain"] and grade["complete"]):
        raise ValueError("Case drift")
    source = origins(shard, ref)
    out = {
        "directed": grade["directed"],
        "total": len(source),
        "included": tracked["included"],
        "group": grade["group"],
        "novel": grade["novel"],
        "unseen": grade["unseen"],
    }
    if not grade["directed"]:
        return out
    p = {**h["plans"]["height"], "operations": v["commands"]["fused_graph"]}
    links = prev.audit.as_trace(hist["proof"][d["owners"]["height"]]["initial"])[
        "correspondence"
    ]
    truth = prev.audit.expected(*prev.audit.reference(ref))
    rows = []
    ease = 0
    for idx, pos in prev.pred.role.positions(s, p).items():
        ops = [p["operations"][i] for i in pos]
        label = prev.pred.identify(bank, idx, ops)
        for i, op, code in zip(pos, ops, bank[idx][label][0], strict=True):
            a, b = links[i]["gt"]
            key = pair(a, b)
            kind, donor, r, L = truth[key]
            if not op:
                if kind != "seam_equal":
                    raise ValueError("Missing instruction")
                continue
            side = int(tuple(a) != donor)
            st = p["stitches"][i]
            z = agreement(
                kind, r, L, (op[0], st[op[1]], st[1 - op[1]], op[2]), tuple(st[side])
            )
            if not z.get("side"):
                raise ValueError("Changed role")
            miss = 1 - z["three"]
            if kind == "ease":
                ease += miss
                continue
            src = source[key]
            if src["r"] != r or src["donor"] != donor or kind != "gather" or code < 3:
                raise ValueError("Wrong origin")
            rows.append(
                {
                    **src,
                    "miss": miss,
                    "area": "revised" if idx in trial["changed"] else "retained",
                    "y": L,
                    "p": op[2],
                    "variable": int(code >= 5),
                    "independent": i,
                    "garment": 0,
                    "pair": (st[side][0], st[1 - side][0]),
                }
            )
    if len(rows) != len(source):
        raise ValueError("Incomplete map")
    fixed = sum(x["miss"] for x in rows if not x["variable"])
    actual = int(not ease and not any(r["miss"] for r in rows))
    if actual != grade["scores"]["median"]["geometric"]:
        raise ValueError("Different score")
    variable = [r for r in rows if r["variable"]]
    for r, g in zip(variable, components(variable), strict=True):
        r["component"] = g
    policy = {k: evaluate(variable, k) for k in SCOPES}
    return {
        **out,
        "seams": rows,
        "actual": actual,
        "ease": ease,
        "fixed": fixed,
        "policies": policy,
    }


def tables(rows):
    if sum(r["total"] for r in rows) != 2592:
        raise ValueError("Reference count")
    directed = [r for r in rows if r["directed"]]
    scores = []
    sources = []
    subsets = {
        "directed": directed,
        "errors": [r for r in directed if not r["actual"]],
        "gains": [r for r in rows if r["included"]],
    }
    if list(map(len, subsets.values())) != [152, 55, 10]:
        raise ValueError("Different cohorts")
    for g, seq in subsets.items():
        for scope in SCOPES:
            vals = [x["policies"][scope] for x in seq]
            scores.append(
                {
                    "group": g,
                    "scope": scope,
                    "n": len(seq),
                    "median": sum(x["actual"] for x in seq),
                    "ease": sum(bool(x["ease"]) for x in seq),
                    "fixed": sum(bool(x["fixed"]) for x in seq),
                    "outside": sum(bool(x["ease"] or x["fixed"]) for x in seq),
                    **{k: sum(v[k] for v in vals) for k in vals[0] if k not in MODES},
                    **{
                        k: sum(
                            x["policies"][scope][k]
                            for x in seq
                            if not x["ease"] and not x["fixed"]
                        )
                        for k in MODES
                    },
                }
            )
        for area in ("revised", "retained"):
            for f in native.FAMILIES:
                a = [
                    r
                    for x in seq
                    for r in x["seams"]
                    if r["area"] == area and r["family"] == f
                ]
                b = [r for r in a if r["miss"]]
                sources.append(
                    {
                        "group": g,
                        "area": area,
                        "family": f,
                        "n": len(a),
                        "miss": len(b),
                        **{
                            k: sum(x[k] for x in b)
                            for k in (
                                "variable",
                                "outside",
                                "one_coeff",
                                "two_coeff",
                                "warning",
                                "unexplained",
                                "self_fail",
                            )
                        },
                        **{
                            k: sum(x["source"] == k for x in b)
                            for k in native.src.KINDS
                        },
                    }
                )
    t = {r["scope"]: r for r in scores if r["group"] == "directed"}
    a, b, c = (t[k] for k in ("component", "independent", "pair"))
    gate = {
        "coverage": int(10 * (a["scale"] - 97) >= 9 * (b["scale"] - 97)),
        "advantage": int(a["scale"] > a["absolute"]),
        "compact": int(5 * a["variables"] <= 4 * c["variables"]),
    }
    gate["advance"] = int(all(gate.values()))
    return {
        "gather_relative_" + k + ".csv": v
        for k, v in (("scores", scores), ("origins", sources), ("gate", [gate]))
    }


def run(root, paired, refs, shards, full, published):
    cfg = read(root / trace.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["code"] == digest(Path(trace.__file__))
        and cfg["refs"] == digest(refs)
        and cfg["paired"] == digest(paired / "paired.json")
        and digest(path) == prev.reader.old.BANK
    ):
        raise ValueError("Input drift")
    m = read(path)
    s = prev.reader.old.pred.decoder(m)
    pop = prev.previous.base.old.cohort(paired, refs)
    data, hashes = native.audit.read_shards(
        shards, {r["garment_id"] for r in pop[: 500 if full else 8]}
    )
    if hashes != {f"val-{i:05d}.jsonl": v for i, v in enumerate(native.audit.VAL)}:
        raise ValueError("Changed shards")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "archives": ARCHIVES,
        "shards": hashes,
        "bank": cfg["bank"],
        "modules": [
            digest(Path(x.__file__))
            for x in (native, native.src, trace, prev, prev.pred, store)
        ],
        "helpers": signature(
            (
                "trace_native_declarations",
                "trace_ease_sources",
                "score_rule_recovery",
                "grade_neutral_joint",
                "score_coupled_images",
            )
        ),
    }

    def case(i, items, sig):
        ref = pop[i - 1]
        return process(items, sig, ref, data[ref["garment_id"]], s, m["bank"])

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, case, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "shards"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
