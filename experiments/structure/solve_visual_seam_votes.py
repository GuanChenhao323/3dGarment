"""Project independently selected commands on the identical S29 raw drawing."""

import argparse
import json
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_walk as base
from experiments.structure import project_allowances as sp
from experiments.structure import visual_seam_votes as model
from sewable.gen.stitch_program import compact, expand

STUDY = model.STUDY + "/solve"
PRED = "a2a8304661c959027daacd9f72695e38fc8d02d840843b18d1694c7fe076ba6e"
OLD = ("mode", "program", "equal")
METHODS = (*OLD, *model.METHODS)
verify = sp.old.grade.old.verify


def protocol(features, paired):
    return {
        "predict": PRED,
        "source": model.protocol(features, paired),
        "solver": sp.protocol(paired),
        "code": digest(Path(__file__)),
    }


def sources(features, root, paired):
    path = root / model.STUDY
    if read(path / "protocol.json") != model.protocol(features, paired):
        raise ValueError("Prediction drift")
    return sp.sources(root, paired), verify(path, PRED), model.inputs(root, paired)


def case(src, i):
    base_data, pred, plans = src
    head, entry, old, proof = sp.case(base_data, i)
    record = checked(*pred, i)
    key = f"case_{i:03d}.json"
    plan = checked(*plans, i)["plans"]["coupled"]
    if (
        record["input"] != plans[1][key]
        or plan["partners"]["operations"] != old["program"]
        or plan["source"]["mode"] != old["mode"]
        or set(record["codes"]) != set(model.METHODS)
    ):
        raise ValueError("Code mismatch")
    codes = {**{k: old[k] for k in OLD}, **record["codes"]}
    if entry["drawing"]["status"] != "ok":
        raise ValueError("S29 source drift")
    for v in codes.values():
        expand(entry["drawing"]["geometry"], v)
    return head, entry, codes, proof + [pred[1][key]], plan


def owners(codes):
    seen = {}
    return {k: seen.setdefault(compact(codes[k]), k) for k in METHODS}


def resolve(entry, codes, record):
    own = owners(codes)
    saved = entry["solutions"]
    if (
        record["owners"] != own
        or set(record["fresh"]) != set(own.values()) - saved.keys()
    ):
        raise ValueError("Solve cache drift")
    return {k: saved[t] if t in saved else record["fresh"][t] for k, t in own.items()}


def rows(features, root, paired, ids):
    src = sources(features, root, paired)
    for i in ids:
        head, entry, codes, proof, _ = case(src, i)
        own = owners(codes)
        new = {
            k: codes[k] for k in METHODS if own[k] == k and k not in entry["solutions"]
        }
        fresh = sp.draw.draw.solve(entry["drawing"], new)["solutions"] if new else {}
        r = {"rank": i, "head": head, "input": proof, "owners": own, "fresh": fresh}
        sol = resolve(entry, codes, r)
        if any(compact(sol[k]) != compact(v) for k, v in entry["solutions"].items()):
            raise ValueError("Cache inconsistency")
        yield r


def run(features, root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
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
    for i, r in zip(ids, rows(features, root, paired, ids), strict=True):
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
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
