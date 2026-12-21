"""Solve the compiled lists on S29 raw drawings before independent grading."""

import argparse
import json
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import cross_placement_choice as old
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_compiled_allowances as prior
from sewable.gen.stitch_program import compact

draw = old.grade.model
STUDY = prior.model.STUDY + "/projection"
SPEC = Path("docs/project-allowances.md")
METHODS = (*prior.METHODS, "equal")


def protocol(paired):
    return {
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "commands": prior.RECEIPT,
        "source": prior.model.protocol(paired),
        "choices": old.CHOICE,
        "selector": old.study.protocol(paired),
        "solver": digest(Path(draw.draw.__file__)),
        "helpers": signature(
            ("run_free_boundary", "free_boundary_lengths", "solve_local_seam_graph")
        ),
    }


def sources(root, paired):
    verify = old.grade.old.verify
    data = []
    for name, h, stamp in [
        (prior.model.STUDY, prior.RECEIPT, prior.model.protocol(paired)),
        (old.study.STUDY, old.CHOICE, old.study.protocol(paired)),
        (draw.STUDY, old.grade.DRAW, draw.stamp(paired)),
    ]:
        if read(root / name / "protocol.json") != stamp:
            raise ValueError("Source drift")
        data.append(verify(root / name, h))
    return draw.archive.archives(root, paired), data


def case(src, i):
    free, data = src
    key = f"case_{i:03d}.json"
    d, c, a = [checked(*path, i) for path in data]
    if not d["input"] == c["input"] == data[2][1][key]:
        raise ValueError("Unpaired inputs")
    f, proof = draw.archive.source(free, i)
    head = c["choice"]["mode"]
    entry = a["entry"] if head else f
    if proof != a["input"] or any(
        entry["rules"][m] != d["rules"][m] for m in ("program", "mode")
    ):
        raise ValueError("Wrong source")
    codes = {**d["rules"], "equal": entry["rules"]["equal"]}
    return head, entry, codes, [a[1][key] for a in data]


def owners(codes):
    seen = {}
    return {
        k: seen.setdefault(compact(codes[k]), k)
        for k in ("mode", "program", "equal", "anonymous", "direction", "named", "open")
    }


def resolve(entry, codes, record):
    own = owners(codes)
    saved = entry["solutions"]
    if (
        record["owners"] != own
        or set(record["fresh"]) != set(own.values()) - saved.keys()
    ):
        raise ValueError("Wrong solve cache")
    return {k: saved[m] if m in saved else record["fresh"][m] for k, m in own.items()}


def rows(root, paired, ids):
    src = sources(root, paired)
    for i in ids:
        head, entry, codes, proof = case(src, i)
        own = owners(codes)
        new = {
            m: codes[m]
            for m, w in own.items()
            if m == w and m not in entry["solutions"]
        }
        fresh = draw.draw.solve(entry["drawing"], new)["solutions"] if new else {}
        r = {"rank": i, "input": proof, "head": head, "owners": own, "fresh": fresh}
        solutions = resolve(entry, codes, r)
        for k, v in entry["solutions"].items():
            if compact(solutions[k]) != compact(v):
                raise ValueError("Different cached solution")
        yield r


def run(root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired)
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
    files = {}
    for i, r in zip(ids, rows(root, paired, ids), strict=True):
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
        if i % 50 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files, {})
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
