"""Separate subdivision changes from displaced free intervals on fixed sewn maps."""

import argparse
import json
from collections import Counter
from pathlib import Path

import paired_fidelity as fidelity
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference

from experiments.structure import free_competition as parent
from experiments.structure import sewn_mapping as engine
from experiments.structure import sewn_verification as src
from sewable.gen.stitch_program import compact

SEALED = "e0d944aec8f5cb622603c775cdcf9736ac6545c8148ea0b2a632f91e24d7206f"
STUDY = "free_intervals"
SPEC = Path("docs/free-intervals.md")
ARMS = {"geometry": "geometry_procedure", "program": "program_emitted"}
CATEGORIES = ("same", "subdivision", "position")
SUBSETS = (
    "all_signed",
    "original",
    "new",
    "new_verified",
    "new_failed",
    "verified",
    "intersection",
)


def intervals(cycles, ports, lengths):
    runs = {}
    isolated = 0
    for p, order in cycles.items():
        starts = [i for i, j in enumerate(order) if (p, j) in ports]
        if not starts:
            isolated += 1
            continue
        n = len(order)
        for a, b in zip(starts, starts[1:] + [starts[0] + n], strict=True):
            v = [(p, order[i % n]) for i in range(a + 1, b)]
            runs[p, order[a]] = (len(v), sum(lengths[k] for k in v))
    if set(runs) != set(ports):
        raise ValueError("Unanchored port")
    return runs, isolated


def gaps(pattern, system):
    cycles = {k: engine.cycle(p) for k, p in pattern.panels.items()}
    lengths = {
        (k, i): float(e.length())
        for k, p in pattern.panels.items()
        for i, e in enumerate(p.edges)
        if (k, i) not in system[2]
    }
    if not all(0 <= v < float("inf") for v in lengths.values()):
        raise ValueError("Invalid length")
    return intervals(cycles, system[2], lengths)


def inspect(left, right, mapping):
    if (
        set(left) != set(mapping)
        or set(right) != set(mapping.values())
        or len(left) != len(right)
    ):
        raise ValueError("Incomplete edge bijection")
    mismatch = Counter()
    steps = []
    for u, v in sorted(mapping.items()):
        a, x = left[u]
        b, y = right[v]
        kind = (
            "same"
            if a == b
            else "missing"
            if not a
            else "extra"
            if not b
            else "subdivision"
        )
        mismatch[kind] += 1
        if kind in ("missing", "extra"):
            mismatch["short"] += int(max(x, y) <= 3)
        steps.append([u, v, a, x, b, y, kind])
    category = (
        "position"
        if mismatch["missing"] + mismatch["extra"]
        else "subdivision"
        if mismatch["subdivision"]
        else "same"
    )
    return {"category": category, "steps": steps, "counts": dict(mismatch)}


def example(r, arm, score, text, gt):
    old = score["original"]
    new = score["sewn"]
    z = r["results"]
    if (
        any(
            z[k]["complete"] != z[k]["signed"] or z[k]["signed"] != s["complete"]
            for k, s in (("original", old), ("sewn", new))
        )
        or old["complete"] > new["complete"]
    ):
        raise ValueError("Unexpected match")
    data = {
        "old": old["verified"],
        "new": new["verified"],
        "old_joint": old["joint"],
        "new_joint": new["joint"],
        "original": old["complete"],
        "signed": new["complete"],
    }
    if not new["complete"]:
        return data
    p = parse_output(text, arm["name"])[0]
    x, y = engine.system(p), engine.system(gt)
    d = {tuple(a): tuple(b) for a, b in r["maps"]["sewn"]}
    if not engine.signed(x, y, r["panels"], d):
        raise ValueError("Invalid correspondence")
    left, n = gaps(p, x)
    right, m = gaps(gt, y)
    a = inspect(left, right, d)
    collapsed = arm["structure"]["collapsed"]
    exact = arm["structure"]["exact"]
    if (
        not collapsed
        and a["category"] != "position"
        or not exact
        and a["category"] == "same"
        and not n
        and not m
    ):
        raise ValueError("Contradictory structural result")
    return {**data, **a, "isolated": n + m, "collapsed": collapsed, "exact": exact}


def selected(r, k):
    if not r["signed"]:
        return False
    fresh = not r["original"]
    return {
        "all_signed": True,
        "original": not fresh,
        "new": fresh,
        "new_verified": fresh and r["new"],
        "new_failed": fresh and not r["new"],
        "verified": r["new"],
        "intersection": r["new"] and r["category"] != "position",
    }[k]


def tables(rows):
    stats = []
    paired = []
    for k in ARMS:
        for subset in SUBSETS:
            data = [r[k] for r in rows if selected(r[k], subset)]
            stats.append(
                {
                    "drawing": k,
                    "subset": subset,
                    "n": len(data),
                    **{t: sum(v["category"] == t for v in data) for t in CATEGORIES},
                    **{
                        t: sum(v[t] for v in data)
                        for t in ("collapsed", "exact", "isolated")
                    },
                    "rescued_position": sum(
                        v["category"] == "position" and v["collapsed"] for v in data
                    ),
                    "rescued_count": sum(
                        v["category"] != "same" and v["exact"] for v in data
                    ),
                    **{
                        "gaps_" + t: sum(v["counts"].get(t, 0) for v in data)
                        for t in ("same", "subdivision", "missing", "extra", "short")
                    },
                }
            )
    for name in ("old", "new", "intersection"):
        for suffix in ("", "_joint"):

            def yes(d, mode=name, field=suffix):
                if mode == "intersection":
                    return int(d["new" + field] and d["category"] != "position")
                return d[mode + field]

            pairs = [(yes(r["program"]), yes(r["geometry"])) for r in rows]
            paired.append(
                {
                    "mode": name,
                    "metric": "joint" if suffix else "verified",
                    **src.counts(pairs),
                }
            )
    return {"free_intervals.csv": stats, "free_interval_pairs.csv": paired}


def run(root, continuation, paired, refs, validation, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    raw, grades = root / parent.STUDY, root / src.STUDY
    files = locked(raw / "all/done.json", src.SOURCE)["files"]
    gf = locked(grades / "all/done.json", SEALED)["files"]
    meta, idx = fidelity.join(continuation)
    if (
        digest(continuation / "all.json") != fidelity.SEALS[2]
        or digest(validation / "graded.json") != fidelity.SEALS[0]
        or meta["base"] != digest(validation / "grade/protocol.json")
        or read(validation / "grade/protocol.json")["reference"] != digest(refs)
    ):
        raise ValueError("Wrong reference")
    cases, texts, seal = answers(paired, validation, False)
    targets = cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "engine": digest(Path(engine.__file__)),
        "grades": SEALED,
        "parent": src.SOURCE,
        "validation": seal,
        "reference": digest(refs),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed study")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            parent.base.check(out, part)
        if part == "all":
            parent.base.check(out, "first")
        saved = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            rawcase = checked(raw, files, i)
            s = checked(grades, gf, i)
            c = read(continuation / f.name)
            ref = targets[i - 1]
            if (
                s["input"][0] != files[f.name]
                or digest(continuation / f.name) != idx[f.name]
                or c["rank"] != i
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("images", "design_id", "garment_id")
                )
            ):
                raise ValueError("Input mismatch")
            gt = (
                reference(ref)[0]
                if any(rawcase[k]["results"]["sewn"]["signed"] for k in ARMS)
                else None
            )
            scores = {
                k: example(
                    rawcase[k],
                    {"name": k, "structure": c["arms"][k]["structure"]},
                    s["scores"][m],
                    texts[k][i - 1],
                    gt,
                )
                for k, m in ARMS.items()
            }
            obj = json.loads(
                compact(
                    {
                        **scores,
                        "rank": i,
                        "source": digest(out / "protocol.json"),
                        "input": [files[f.name], gf[f.name], idx[f.name]],
                    }
                )
            )
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different gaps")
            rows.append(obj)
            saved[f.name] = digest(f)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, saved, reports)
        parent.base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "continuation", "paired", "refs", "validation"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
