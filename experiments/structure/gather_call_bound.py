"""Test whether a source sewing call admits a single gather amount."""

import argparse
from collections import defaultdict
from pathlib import Path

from experiments.structure import gather_parameter_bound as src

old = src.old
model = src.model
cross = src.cross
base = src.base
grade = src.grade
audit = src.audit
STUDY = "gather_call_bound"
SPEC = Path("docs/gather-call-bound.md")
ARCHIVES = {
    **src.ARCHIVES,
    src.STUDY: "53358e9e32e38d0fda31b8d24d04d3eb85cf8a4d4db06007b8bf39bdcb65bb16",
}
FAMILIES = ("meta", "sleeve", "levels", "cuff", "rest")
MEASURES = (
    "n",
    "outside",
    "warning",
    "unexplained",
    "one_coeff",
    "two_coeff",
    "self_fail",
)


def family(name):
    if name == "MetaGarment":
        return "meta"
    if name in ("Sleeve", "BodiceHalf"):
        return "sleeve"
    if name == "SkirtLevels":
        return "levels"
    return "cuff" if "Cuff" in name else "rest"


def trace(shard, ref):
    rows = src.trace(shard, ref)
    graph = audit.ConstraintGraph.from_json(shard["constraints"])
    p = audit.Pattern.from_json(shard["pattern"])
    encoded, _ = base.reference(ref)
    names = {}
    seen = set()
    for name in p.panels:
        names[name] = audit._safe_name(name, seen)
    for s in p.stitches:
        c = graph.seam_relation_for_stitch(s.a, s.b)
        if c.type != "gather":
            continue
        a, b = [(names[c.args[k][0]], c.args[k][1]) for k in ("a", "b")]
        z = rows[base.pair(a, b)]
        meta = c.meta
        nonunit = sum(abs(x - 1) > 1e-6 for x in meta.get("ruffle", []))
        x = encoded.edge(a).length()
        y = encoded.edge(b).length()
        z.update(
            family=family(meta["lineage"]["class"]),
            call=meta["rule_seq"],
            panels=(a[0], b[0]),
            outside=int(z["leaf"] is None),
            warning=int(bool(meta.get("program_warning"))),
            unexplained=int(bool(meta.get("program_factor_unexplained"))),
            one_coeff=int(nonunit == 1),
            two_coeff=int(nonunit == 2),
            self_fail=int(abs(x / z["r"] - y) > 3),
            n=1,
        )
    return rows


def counts(items):
    return {k: sum(x[k] for x in items) for k in MEASURES}


def intervention(seams, f):
    """Counts additional complete sets, keeping all previously correct groups."""
    invalid = False
    calls = set()
    failed = []
    selected = []
    for x in seams:
        chosen = f == "all" or x["family"] == f
        if chosen:
            selected.append(x)
        if not src.hit(x, x["p"]):
            failed.append(x)
            if chosen:
                calls.add(x["call"])
                a, b = src.interval(x["r"], x["y"])
                invalid |= a > b
    needed = bool(calls)
    mixed = needed and any(f != "all" and x["family"] != f for x in failed)
    free = needed and not mixed and not invalid

    def possible(split):
        groups = defaultdict(list)
        for x in selected:
            key = (x["call"], x["panels"] if split else None)
            groups[key].append(x)
        for group in groups.values():
            if all(src.hit(x, x["p"]) for x in group):
                continue
            bounds = [src.interval(x["r"], x["y"]) for x in group]
            if max(a for a, _ in bounds) > min(b for _, b in bounds):
                return False
        return True

    call = free and possible(False)
    panels = free and possible(True)
    if not call <= panels <= free:
        raise ValueError("Non-nested grouping")
    return {
        "needed": int(needed),
        "mixed": int(mixed),
        "range": int(invalid),
        "free": int(free),
        "panel": int(panels),
        "call": int(call),
        "one_call": int(call and len(calls) == 1),
        "one_panel_call": int(panels and len(calls) == 1),
    }


def evaluate(items, sig, ref, shard):
    raw, loc, prior, draw, z, original = items
    if original["input"] != sig[:5]:
        raise ValueError("Unpaired")
    origins = trace(shard, ref)
    obj = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]["drawing"][
        "geometry"
    ]
    m = cross.address_map(loc, z["order"])
    details = []
    for j, side, r, y in prior["target"] or []:
        a, b, _ = obj["stitches"][j]
        u, v = m[tuple(a)], m[tuple(b)]
        x = origins[base.pair(u, v)]
        if x["r"] != r or x["donor"] != (u, v)[side]:
            raise ValueError("Changed request")
        details.append({**x, "y": y, "j": j})
    arms = {}
    for k, control in original["arms"].items():
        codes = draw["decisions"][k]
        seams = [{**s, "p": codes[s["j"]][2]} for s in details]
        if src.compare(seams) != control:
            raise ValueError("Parameter audit drift")
        arms[k] = {}
        for f in (*FAMILIES, "all"):
            failures = [
                s
                for s in seams
                if (f == "all" or s["family"] == f) and not src.hit(s, s["p"])
            ]
            arms[k][f] = {**intervention(seams, f), **counts(failures)}
    return {
        **{k: original[k] for k in ("separated", "order", "unseen", "novel", "new")},
        "origins": {
            f: counts([s for s in origins.values() if f == "all" or s["family"] == f])
            for f in (*FAMILIES, "all")
        },
        "arms": arms,
    }


def gate(scores):
    def both(fn):
        return int(all(fn(m, n) for m, n in scores))

    half = both(lambda m, n: 2 * m["free"] >= n > 0)
    shared = both(lambda m, n: 10 * m["call"] >= 9 * m["free"] > 0)
    split = both(lambda m, n: 10 * m["panel"] >= 9 * m["free"] > 0)
    policy = (
        "multi" if not half else "call" if shared else "panel" if split else "inspect"
    )
    return {"half": half, "call90": shared, "panel90": split, "policy": policy}


def tables(rows):
    origins = []
    errors = []
    scores = []
    for g, n in (
        ("all", 500),
        ("separated", 296),
        ("unseen", 111),
        ("novel", 42),
        ("new", 20),
    ):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population drift")
        for f in (*FAMILIES, "all"):
            origins.append(
                {
                    "group": g,
                    "family": f,
                    **{k: sum(r["origins"][f][k] for r in seq) for k in MEASURES},
                }
            )
        for k in src.ARMS:
            chosen = [r["arms"][k] for r in seq if k in r["arms"]]
            miss = sum(r["all"]["needed"] for r in chosen)
            for f in (*FAMILIES, "all"):
                fields = (
                    *MEASURES,
                    "needed",
                    "mixed",
                    "range",
                    "free",
                    "panel",
                    "call",
                    "one_call",
                    "one_panel_call",
                )
                z = {t: sum(a[f][t] for a in chosen) for t in fields}
                errors.append(
                    {
                        "group": g,
                        "arm": k,
                        "family": f,
                        "designs": n,
                        "directed": len(chosen),
                        "miss": miss,
                        **z,
                    }
                )
                if g == "separated" and f == "meta":
                    scores.append((z, miss))
    if [n for _, n in scores] != [68, 84]:
        raise ValueError("Missing failures")
    return {
        "call_bound_origins.csv": origins,
        "call_bound_errors.csv": errors,
        "call_bound_gate.csv": [gate(scores)],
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
            for m in (model, old, cross, base, grade, audit, src)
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
