"""Necessary conditions for changing the solver while keeping the generated program fixed."""

import argparse
from itertools import combinations
from pathlib import Path

from fixed_reader_limit import common
from predict_stitch_program import digest, read, record_json

from experiments.structure import reader_coverage as data
from experiments.structure import signed_panel_reach as prev

SPEC = Path("docs/fixed-program-bound.md")
STUDY = "fixed_program_bound"
base = prev.base
rule = prev.rule
reach = prev.reach
READERS = {"program": ("least_E", "least_P"), "geometry": ("full_G", "full_C")}
ARCHIVES = {
    prev.STUDY: "fb1bd5458e6e69a5e2959db29bfea948139f43593be3ff3000395cc42841b1b1",
    data.STUDY: "fe191c62a3d449ee34304ad472ef4dd71889796a3f9a214f6e1a4215912db3bb",
    data.transfer.src.STUDY: "762c6bede10871bc642e6f7b1a4f5c2220cbec95d16839b8ec59e3477180fa4d",
}
TOL = 3.000001


def polygon(x, y, ops, h=TOL):
    # Each boundary pair gives a candidate corner, including zero-width boxes.
    rows = [(-1.0, 0.0, -x[0]), (1.0, 0.0, x[1]), (0.0, -1.0, -y[0]), (0.0, 1.0, y[1])]
    for op in ops:
        if op[0] == "seam_equal":
            rows.extend([(1.0, -1.0, h), (-1.0, 1.0, h)])
        elif op[0] == "gather":
            r = op[3]
            rows.extend([(1.0, -r, h * r), (-1.0, r, h * r)])
        elif op[0] == "ease":
            r = 1 + op[3]
            rows.extend([(1.0, -r, h * r), (-1.0, 1.0, h)])
        else:
            raise ValueError("Unsupported operation")
    for (a, b, d), (e, f, g) in combinations(rows, 2):
        det = a * f - b * e
        if not det:
            continue
        u = (d * f - b * g) / det
        v = (a * g - d * e) / det
        if all(t * u + s * v <= c + 1e-8 for t, s, c in rows):
            return True
    return False


def fits(x, y, ops):
    result = bool(common(x, y, ops, h=TOL))
    if result != polygon(x, y, ops):
        raise ValueError("Polygon disagreement")
    return result


def assess(p, gt, labels, links, seq):
    ref = prev.old.evaluator.recover(p, gt, labels, links)
    if not len(p.stitches) == len(ref) == len(labels) > 0:
        raise ValueError("Not complete")
    commands = [{rule.pair(*op[1:3]): op for op in cmd} for cmd in seq]
    if any(v.keys() != ref.keys() for v in commands):
        raise ValueError("Commands at wrong addresses")
    pins = reach.locked(p)

    def length(key):
        return reach.length_interval(
            p.edge(key), *[0 if i in pins else 10 for i in reach.vertices(p, key)]
        )

    rows = []
    for key, (kind, a, b, t, l) in ref.items():
        spec = [kind, a, b, t]
        x, y = length(a), length(b)
        allowed = fits(x, y, [spec])
        states = []
        for v in commands:
            op = v[key]
            acc = rule.agreement(kind, t, l, op, a)
            role = bool(acc.get("side"))
            correct = bool(acc.get("three"))
            possible = correct and fits(x, y, [spec, op])
            if possible and not allowed:
                raise ValueError("Unreachable witness")
            states.append({"role": role, "correct": correct, "possible": possible})
        rows.append({"pair": key, "kind": kind, "reference": allowed, "states": states})
    return rows


def aggregate(rows):
    readers = []
    for i in range(2):
        readers.append(
            {
                k: int(all(r["states"][i][k] for r in rows))
                for k in ("role", "correct", "possible")
            }
        )
    free = int(all(r["reference"] for r in rows))
    select = int(all(any(s["possible"] for s in r["states"]) for r in rows))
    return {
        "readers": readers,
        "whole": max(x["possible"] for x in readers),
        "select": select,
        "numbers": free * readers[0]["role"],
        "reference": free,
    }


def case(arm, text, item, history, ref, prior, cohort, extra):
    readers = READERS[arm]
    primary, other = [cohort["outputs"][k] for k in readers]
    ctrl = history["results"][arm + "_procedure"]
    if not ctrl["complete"]:
        if primary[2] or other[2]:
            raise ValueError("Verified incomplete")
        return None
    if prior["group"] != "complete":
        raise ValueError("Different initial assignment")
    p = base.parse_output(text, arm)[0]
    _, lookup = base.reconstruct(p, item["variants"], "procedure")
    if arm == "program":
        _, model = base.reconstruct(p, item["variants"], "emitted")
        seq = (model, lookup)
    else:
        seq = (lookup, extra["plan"]["projection"]["operations"])
    gt, decl = base.reference(ref)
    labels = rule.expected(gt, decl)
    links = history["proof"][arm]["initial"]
    rows = assess(p, gt, labels, links, seq)
    v = aggregate(rows)
    for j, (requests, output) in enumerate(zip(seq, (primary, other), strict=True)):
        z = v["readers"][j]
        scores = rule.score(
            labels, [(s.a, s.b, s.flip) for s in p.stitches], requests, links
        )["all"]
        if scores["full_side"] != z["role"] or scores["full_rule"] != z["correct"]:
            raise ValueError("Original rule scoring drift")
        if arm == "program" or j == 0:
            old = history["results"][
                arm + ("_emitted" if arm == "program" and j == 0 else "_procedure")
            ]
            if old["full_rule"] != z["correct"] or old["joint"] != output[3]:
                raise ValueError("Control mismatch")
        if output[3] > z["possible"]:
            raise ValueError("Excluded an observed success")
        z.update(verified=int(output[2]), joint=int(output[3]))
    leader = v["readers"][0]
    if (leader["possible"] and not prior["plans"]["both10"]) or (
        v["reference"] and not prior["plans"]["length10"]
    ):
        raise ValueError("Inconsistent with signed ceiling")
    return {**v, "seams": rows}


def stage(v):
    a = v["readers"][0]
    for k in ("role", "correct", "reference", "possible", "joint"):
        if not (v if k == "reference" else a)[k]:
            return k
    return "pass"


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    counts = []
    limits = []
    failures = []
    for arm, n, hits in (("program", 126, (64, 58)), ("geometry", 141, (63, 69))):
        data = [x[arm] for x in rows if x[arm]]
        if len(data) != n:
            raise ValueError("Changed completeness")
        for j, key in enumerate(READERS[arm]):
            t = {
                k: sum(x["readers"][j][k] for x in data)
                for k in ("verified", "joint", "role", "correct", "possible")
            }
            if t["joint"] != hits[j]:
                raise ValueError("Joint drift")
            counts.append(
                {
                    "arm": arm,
                    "reader": key,
                    "n": 500,
                    "complete": n,
                    **t,
                    "headroom": t["possible"] - t["joint"],
                }
            )
        gap = [
            r
            for r in data
            if r["readers"][0]["verified"] and not r["readers"][0]["joint"]
        ]
        summary = {
            k: sum(r[k] for r in data)
            for k in ("whole", "select", "numbers", "reference")
        }
        result = counts[-2]
        limits.append(
            {
                "arm": arm,
                "n": 500,
                "primary_joint": hits[0],
                **summary,
                "gap": len(gap),
                **{
                    "gap_" + k: sum(r[k] for r in gap)
                    for k in ("select", "numbers", "reference")
                },
                "fixed_saturated": int(result["headroom"] == 0),
                "selection_room": int(summary["select"] >= hits[0] + 5),
                "number_room": int(summary["numbers"] >= hits[0] + 5),
            }
        )
        for k in ("role", "correct", "reference", "possible", "joint", "pass"):
            failures.append(
                {
                    "arm": arm,
                    "first": k,
                    "n": sum(stage(x) == k for x in data),
                    "verified_only": sum(stage(x) == k for x in gap),
                }
            )
    return {
        "fixed_command_counts.csv": counts,
        "fixed_command_options.csv": limits,
        "fixed_command_stages.csv": failures,
    }


def run(val, adr, refs, root, published):
    base.private(root)
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    arc = [(root / k, prev.p.src.bind(root / k, h)) for k, h in ARCHIVES.items()]
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "sources": hashes,
        "refs": digest(refs),
        "dependencies": [
            digest(Path(m.__file__))
            for m in (base, rule, reach, prev.old.evaluator, data)
        ],
        "common": digest(Path("scripts/fixed_reader_limit.py")),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if stamp != read(out / "protocol.json"):
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            prior, cohort, extra = [base.archive(path, f, i) for path, f in arc]
            draw, history, sig = get(i)
            if (
                cohort["input"][0] != sig["grade8"]
                or extra["input"][0] != sig["draw8"]
                or cases[i - 1]["design_id"] != truth[i - 1]["design_id"]
            ):
                raise ValueError("Unpaired")
            v = {"rank": i, "input": [f[key] for _, f in arc]}
            for arm in READERS:
                v[arm] = case(
                    arm,
                    texts[arm][i - 1],
                    draw["drawings"][arm],
                    history,
                    truth[i - 1],
                    prior[arm],
                    cohort,
                    extra,
                )
            rows.append(v)
            if i % 100 == 0:
                print(i, flush=True)
        prev.p.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
