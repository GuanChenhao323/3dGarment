"""Compare late and joint programs with frozen geometry and controls."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import draw_late_port_reader as draw
from experiments.structure import grade_port_panels as grade
from sewable.gen.stitch_program import compact

g = grade.g
base = grade.base
STUDY = draw.reader.model.STUDY + "/late_execution"
LATE_DRAW = "4e12b05f51c4666c6fc2193b010a2775272c52f4eb2873c0b25aaae5fa77c439"
METHODS = ("plain", "late", "structure", "typed")
PAIRS = [("typed", "late"), ("structure", "late"), ("late", "plain")]


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "model": draw.protocol(features, paired),
        "grade": grade.protocol(features, paired, refs),
        "predictions": LATE_DRAW,
    }


def project(entry, plan, codes, solution):
    if entry["status"] != "ok" or codes == plan["operations"]:
        if solution != {"owner": "plain"}:
            raise ValueError("Missing reuse")
        return None
    equal = entry["solutions"]["equal"]
    if codes == [0] * len(codes):
        if solution != {"owner": "equal"}:
            raise ValueError("Wrong equality reference")
        return {"equal": equal, "program": equal}
    return {"equal": equal, "program": solution["program"]}


def grade_one(plain, entry, plan, codes, solution, ref):
    sol = project(entry, plan, codes, solution)
    if sol is None:
        return plain, {"owner": "plain"}
    pair = grade.old.reference(ref)
    z, proof = grade.grade(
        entry["geometry"], codes, sol, ref, pair, grade.old.expected(*pair)
    )
    for key, value in z.items():
        if (
            key.startswith(("raw_", "equal_"))
            and not key.endswith("_attached")
            and value != plain[key]
        ):
            raise ValueError("Changed geometry control")
    return z, proof


def rows(features, root, paired, refs, ids):
    src = draw.archives(root, features, paired)
    folder = root / grade.STUDY
    parent = digest(folder / "all/done.json")
    prior = g.sp.verify(folder, parent)
    late = g.sp.verify(root / draw.STUDY, LATE_DRAW)
    if read(folder / "protocol.json") != grade.protocol(features, paired, refs) or read(
        late[0] / "protocol.json"
    ) != draw.protocol(features, paired):
        raise ValueError("Parent drift")
    truth = cohort(paired, refs)
    for i in ids:
        hashes, entry, plan, codes = draw.inputs(src, i)
        p = checked(*prior, i)
        d = checked(*late, i)
        if hashes != d["input"] or p["input"][0] != hashes[1]:
            raise ValueError("Crossed inputs")
        scores = {m: p["scores"][m] for m in METHODS if m != "late"}
        scores["late"], proof = grade_one(
            scores["plain"], entry, plan, codes, d["result"], truth[i - 1]
        )
        key = f"case_{i:03d}.json"
        yield {
            "rank": i,
            "parent": parent,
            "input": [prior[1][key], late[1][key]],
            "scores": scores,
            "proof": proof,
            **{k: p[k] for k in ("group", "novel", "unseen")},
        }


def tables(result):
    scores = []
    pairs = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Different denominator")
        for m in METHODS:
            v = [r["scores"][m] for r in rows]
            scores.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(x[k] for x in v) for k in v[0]},
                }
            )
        for m, b in [*PAIRS, *[(name, "same_equal") for name in METHODS]]:
            for key, x, stats in grade.contrast(rows, m, b):
                pairs.append(
                    {
                        "support": tag,
                        "method": m,
                        "control": b,
                        "metric": key,
                        "net": int(x.sum()),
                        "rise": int(sum(x > 0)),
                        "fall": int(sum(x < 0)),
                        **{
                            k: stats[k]
                            for k in (
                                "groups",
                                "positive",
                                "negative",
                                "lo_ppm",
                                "hi_ppm",
                                "delta_ppm",
                            )
                        },
                    }
                )
    return {
        "late_port_drawings.csv": scores,
        "late_port_drawing_pairs.csv": pairs,
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
