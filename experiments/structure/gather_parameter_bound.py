"""Quantify the program repair possible with one gather ratio per recorded parameter."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import trace_ease_sources as audit

from experiments.structure import grade_paired_roles as grade
from experiments.structure import plan_matched_exchange as cross

old = cross.old
model = cross.model
base = cross.sep.base
SPEC = Path("docs/gather-parameter-bound.md")
STUDY = "gather_parameter_bound"
ARCHIVES = {
    "draw": cross.ARCHIVES["draw"],
    "closure_localization": cross.ARCHIVES["closure_localization"],
    cross.STUDY: "0fbb8bb76dcd8ff0dbaa7d21a038b1bb469cb32b739b7d304ac53a2d093ee927",
    grade.pred.STUDY: "f29f7ffe125b9e91cfbe9d9fd60a67d78ea5fb3a4d24fd865155e31de6bc26fa",
    grade.STUDY: "1186a566fc60be9034cbd98f3ca4fb9f667c6efac9481b69a3b8e62d311013f1",
}
ARMS = ("original", "ce")
KINDS = ("direct", "factor", "unnamed", "multiple", "other")
OUTCOMES = (
    "base",
    "member",
    "tied",
    "free",
    "one",
    "several",
    "outside",
    "conflict",
    "range",
)


def provenance(meta):
    params = meta["lineage"]["design_params"]
    if not params:
        return "unnamed", None
    if len(params) > 1:
        return "multiple", None
    if (
        not params[0].endswith("ruffle")
        or meta.get("ruffle_unparsed")
        or "projection" in meta.get("sources", [])
        or "ruffle" not in meta
    ):
        return "other", None
    origin = "factor" if meta.get("declared_via") == "program_geometry" else "direct"
    return origin, params[0]


def trace(shard, ref):
    # The original audit checks IDs, encoded geometry, all types, ordered endpoint
    # identities, rounded factors and coverage against the paired cohort.
    audit.trace(shard, ref)
    pattern = audit.Pattern.from_json(shard["pattern"])
    graph = audit.ConstraintGraph.from_json(shard["constraints"])
    seen = set()
    names = {p: audit._safe_name(p, seen) for p in pattern.panels}
    sources = {}
    for s in pattern.stitches:
        c = graph.seam_relation_for_stitch(s.a, s.b)
        if c.type != "gather":
            continue
        a, b = [tuple(c.args[k]) for k in ("a", "b")]
        u, v = (names[a[0]], a[1]), (names[b[0]], b[1])
        key = base.pair(u, v)
        kind, path = provenance(c.meta)
        if key in sources or c.provenance != "harvested":
            raise ValueError("Bad source")
        sources[key] = {
            "source": kind,
            "leaf": path,
            "donor": u,
            "r": round(c.args["r"], audit.RATIO_DECIMALS),
        }
    return sources


def interval(r, y):
    if r <= 0 or y < 0:
        raise ValueError("Invalid reference")
    low, high = Fraction(11, 10), Fraction(3)
    if y == 0:
        return low, high
    t = Fraction(str(r))
    tol = 3 * t / Fraction(str(y))
    return max(low, t - tol), min(high, t + tol)


def hit(x, value):
    return abs(value - x["r"]) * x["y"] / x["r"] <= 3


def compare(seams):
    groups = defaultdict(list)
    outside = False
    invalid = False
    by_kind = {k: Counter() for k in KINDS}
    for x in seams:
        key = x["source"]
        ok = hit(x, x["p"])
        by_kind[key]["n"] += 1
        by_kind[key]["miss"] += int(not ok)
        if x["leaf"] is None:
            outside |= not ok
        else:
            groups[x["leaf"]].append(x)
        lo, hi = interval(x["r"], x["y"])
        invalid |= lo > hi
    needed = multi = compatible = blocked = 0
    member = True
    for items in groups.values():
        bounds = [interval(x["r"], x["y"]) for x in items]
        valid = max(a for a, _ in bounds) <= min(b for _, b in bounds)
        if len(items) > 1:
            multi += 1
            compatible += int(valid)
        if all(hit(x, x["p"]) for x in items):
            continue
        needed += 1
        blocked += int(not valid)
        can_use = any(all(hit(x, t["p"]) for x in items) for t in items)
        if can_use and not valid:
            raise ValueError("Rounded boundary")
        member &= can_use
    free = not (outside or invalid)
    tied = free and not blocked
    result = {
        "base": int(not outside and not needed),
        "member": int(member and not outside),
        "tied": int(tied),
        "free": int(free),
        "one": int(tied and needed == 1),
        "several": int(tied and needed > 1),
        "outside": int(outside and not invalid),
        "conflict": int(free and not tied),
        "range": int(invalid),
        "multi": multi,
        "compatible": compatible,
        "leaves": len(groups),
        "needed": needed,
        "kinds": {k: dict(c) for k, c in by_kind.items()},
    }
    if (
        not result["base"] <= result["member"] <= result["tied"] <= result["free"]
        or sum(
            result[k]
            for k in ("base", "one", "several", "outside", "conflict", "range")
        )
        != 1
    ):
        raise ValueError("Non-partition")
    return result


def evaluate(items, sig, ref, shard):
    raw, loc, prior, draw, z = items
    if (
        prior["input"][2:4] != sig[:2]
        or z["input"][1:3] != sig[:2]
        or z["input"][4:] != [sig[3], sig[2]]
        or prior["order"] != z["order"]
    ):
        raise ValueError("Wrong pairing")
    origin = trace(shard, ref)
    truth = base.expected(*base.reference(ref))
    if len(origin) != sum(t[0] == "gather" for t in truth.values()):
        raise ValueError("Missing source")
    obj = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]["drawing"][
        "geometry"
    ]
    m = cross.address_map(loc, z["order"])
    target = cross.target(obj, m, truth) if m else None
    if target != prior["target"]:
        raise ValueError("Different target")
    details = []
    for j, side, r, y in target or []:
        a, b, _ = obj["stitches"][j]
        u, v = m[tuple(a)], m[tuple(b)]
        entry = origin[base.pair(u, v)]
        if entry["donor"] != (u, v)[side] or entry["r"] != r:
            raise ValueError("Source direction or value drift")
        details.append({"j": j, "y": y, **entry})
    arms = {}
    for k in ARMS:
        codes = draw["decisions"][k]
        stats = cross.recover(target, codes)
        if stats != z["scores"][k]:
            raise ValueError("Role drift")
        if stats["sides"]:
            seams = [{**s, "p": codes[s["j"]][2]} for s in details]
            arms[k] = compare(seams)
            if arms[k]["base"] != stats["amounts"]:
                raise ValueError("Amount drift")
    return {
        **{k: z[k] for k in ("separated", "order", "unseen", "novel")},
        "new": int(z["separated"] and "ce" in arms and "original" not in arms),
        "arms": arms,
        "origins": dict(Counter(x["source"] for x in origin.values())),
    }


def gate(z):
    miss = z["directed"] - z["base"]
    extra = z["tied"] - z["base"]
    return {
        "arm": z["arm"],
        "miss": miss,
        "rescue": extra,
        "half": int(miss > 0 and 2 * extra >= miss),
        "agreement": int(z["multi"] > 0 and 10 * z["compatible"] >= 9 * z["multi"]),
        "member_half": int(extra > 0 and 2 * (z["member"] - z["base"]) >= extra),
    }


def tables(rows):
    summaries = []
    by_kind = []
    decisions = []
    for group, n in (
        ("all", 500),
        ("separated", 296),
        ("unseen", 111),
        ("novel", 42),
        ("new", 20),
    ):
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Population drift")
        for k in ARMS:
            selected = [r["arms"][k] for r in seq if k in r["arms"]]
            z = {
                "group": group,
                "arm": k,
                "n": n,
                "order": sum(r["order"] for r in seq),
                "directed": len(selected),
                **{
                    f: sum(s[f] for s in selected)
                    for f in (*OUTCOMES, "leaves", "multi", "compatible")
                },
            }
            summaries.append(z)
            if group == "separated":
                if z["directed"] != {"ce": 86, "original": 70}[k] or z["base"] != 2:
                    raise ValueError("Unexpected eligibility")
                decisions.append(gate(z))
            for src in KINDS:
                by_kind.append(
                    {
                        "group": group,
                        "arm": k,
                        "source": src,
                        "population": sum(r["origins"].get(src, 0) for r in seq),
                        "directed": sum(t["kinds"][src].get("n", 0) for t in selected),
                        "miss": sum(t["kinds"][src].get("miss", 0) for t in selected),
                    }
                )
    for d in decisions:
        d["advance"] = int(all(g["half"] and g["agreement"] for g in decisions))
    return {
        "parameter_bound_scores.csv": summaries,
        "parameter_bound_sources.csv": by_kind,
        "parameter_bound_gate.csv": decisions,
    }


def run(root, paired, refs, shards, published):
    old.private(root)
    tag = old.read(root / grade.STUDY / "protocol.json")
    if (
        old.digest(paired / "paired.json") != tag["paired"]
        or old.digest(refs) != tag["refs"]
    ):
        raise ValueError("Unexpected references")
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    cohort = old.cohort(paired, refs)
    data, hashes = audit.read_shards(shards, {r["garment_id"] for r in cohort})
    if hashes != {f"val-{i:05d}.jsonl": v for i, v in enumerate(audit.VAL)}:
        raise ValueError("Different shards")
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "refs": tag["refs"],
        "paired": tag["paired"],
        "shards": hashes,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (model, old, cross, base, grade, audit)
        ],
        "helpers": model.signature(
            ("trace_native_declarations", "score_rule_recovery", "score_stitch_program")
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    rows = []
    for i, ref in enumerate(cohort, 1):
        sig = [f[f"case_{i:03d}.json"] for _, f in arc]
        items = [old.checked(p, f, i) for p, f in arc]
        result = evaluate(items, sig, ref, data[ref["garment_id"]])
        rows.append({"rank": i, "input": sig, **result})
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 100 == 0:
            print(i, flush=True)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs", "shards"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
