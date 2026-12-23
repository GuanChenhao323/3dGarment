"""Freeze acceptance of already solved panels without reference geometry or scores."""

import argparse
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from solve_local_seam_graph import residual

from experiments.structure import draw_late_port_reader as draw
from sewable.gen.stitch_program import compact, expand

base = draw.base
STUDY = draw.reader.model.STUDY + "/accept"
SPEC = Path("docs/port-acceptance.md")
LATE = "4e12b05f51c4666c6fc2193b010a2775272c52f4eb2873c0b25aaae5fa77c439"
METHODS = ("plain", "late", "structure", "typed")
POLICIES = ("always", "complete", "subset")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": draw.protocol(features, paired),
        "solutions": LATE,
    }


def decide(before, after):
    return {
        "always": True,
        "complete": not after,
        "subset": not after or after < before,
    }


def choose(p, obj, codes, record):
    if record["status"] != "ok":
        raise ValueError("Unexpected failure in sealed cohort")
    ops = expand(obj, codes)
    if not ops:
        raise ValueError("Empty program")
    q = restore(p, **record["step"])
    before, after = [
        {j for j, op in enumerate(ops) if residual(d, op) > 3} for d in (p, q)
    ]
    return {
        "before": sorted(before),
        "after": sorted(after),
        "take": decide(before, after),
    }


def resolve(drawing, m):
    entry = drawing[m]
    if "owner" in entry:
        entry = drawing[entry["owner"]]
    if entry["status"] != "ok":
        raise ValueError("Unexpected rejected drawing")
    return entry


def rows(features, root, paired, ids):
    src = draw.archives(root, features, paired)
    folder = root / draw.STUDY
    if digest(folder / "all/done.json") != LATE or read(
        folder / "protocol.json"
    ) != draw.protocol(features, paired):
        raise ValueError("Late drift")
    base.check(folder, "all")
    files = read(folder / "all/done.json")["files"]
    for i in ids:
        hashes, plain, plan, codes = draw.inputs(src, i)
        archive = checked(folder, files, i)
        if hashes != archive["input"]:
            raise ValueError("Changed parent")
        late = archive["result"]
        if "owner" in late:
            sln = plain["solutions"]["equal" if late["owner"] == "equal" else "program"]
        else:
            sln = late["program"]
        drawings = checked(*src[1], i)["drawings"]
        typed = checked(*src[0], i)["plans"]["typed"]["operations"]
        out = {}
        for m in METHODS:
            if m == "late":
                entry = plain
                prog = codes
                solution = sln
            else:
                entry = resolve(drawings, m)
                prog = plan["operations"] if m == "plain" else typed
                solution = entry["solutions"]["program"]
            obj = entry["geometry"]
            p = parse_output(compact(obj), "geometry")[0]
            out[m] = {
                "program": choose(p, obj, prog, solution),
                "equal": choose(p, obj, [0] * len(prog), entry["solutions"]["equal"]),
            }
        if out["late"]["equal"] != out["plain"]["equal"]:
            raise ValueError("Different controls")
        yield {
            "rank": i,
            "input": [*hashes, files[f"case_{i:03d}.json"]],
            "choices": out,
        }


def run(features, root, paired, first, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first and not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    if not first:
        base.check(out, "first")
    part = "first" if first else "all"
    if published:
        base.check(out, part)
    ids = PILOT if first else range(1, 501)
    files = {}
    for i, r in zip(ids, rows(features, root, paired, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        obj = {**r, "source": digest(out / "protocol.json")}
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Different choice")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
