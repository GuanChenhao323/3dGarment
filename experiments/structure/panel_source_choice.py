"""Select panel coordinates by two-valued length constraints without labels."""

import argparse
import json
from itertools import islice, product
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from minimum_seam_radius import individual
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_reach import floor_error
from solve_local_seam_graph import residual

from experiments.structure import replay_placement_choice as prior
from sewable.gen.stitch_program import compact, expand

base = prior.base
model = prior.draw
chooser = prior.chooser
RULES = chooser.RULES
STUDY = "panel_source_choice"
SPEC = Path("docs/panel-source-choice.md")
CHOICE = "9fdc002746ee667de04c989eed1043ca74eb00e4c7eecfb178eee23c5f00cb7a"
LIMIT = 8


def protocol(paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": prior.protocol(paired),
        "choice": CHOICE,
    }


def assignments(domains, clauses):
    # A row is the allowed pairs at a single stitch.
    domains = list(domains)
    change = True
    while change:
        change = False
        for a, b, allowed in clauses:
            valid = [
                (u, v)
                for u, v in allowed
                if u in domains[a] and v in domains[b] and (a != b or u == v)
            ]
            if not valid:
                return
            for j, k in enumerate((a, b)):
                keep = tuple(sorted({p[j] for p in valid}))
                if domains[k] != keep:
                    domains[k] = keep
                    change = True
    for i, values in enumerate(domains):
        if not values:
            return
        if len(values) > 1:
            for val in values:
                yield from assignments(
                    [*domains[:i], (val,), *domains[i + 1 :]], clauses
                )
            return
    yield tuple(v[0] for v in domains)


def constraints(objects, ops):
    patterns = [parse_output(compact(obj), "geometry")[0] for obj in objects]
    slots = {panel["name"]: i for i, panel in enumerate(objects[0]["panels"])}
    clauses = []
    for op in ops:
        (a, b) = map(tuple, op[1:3])
        x, y = slots[a[0]], slots[b[0]]
        u, v = [[individual(p.edge(k), 10.0)[1] for p in patterns] for k in (a, b)]
        allowed = [
            (i, j)
            for i, j in product(range(2), repeat=2)
            if (x != y or i == j) and floor_error(op, u[i], v[j]) <= 3.000001
        ]
        clauses.append((x, y, allowed))
    return clauses


def combine(objects, bits):
    panels = [objects[b]["panels"][i] for i, b in enumerate(bits)]
    if len(panels) != len(objects[0]["panels"]):
        raise ValueError("Missing panel")
    return {**objects[0], "panels": panels}


def verdict(obj, ops, sol):
    if sol["status"] != "ok":
        return sol["status"]
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **sol["step"])
    if any(residual(q, op) > 3 for op in ops):
        return "residual"
    return "cut" if failures(q) else "ok"


def propose(entries, rule, head):
    whole = entries[head]
    result = {"head": head, "attempts": [], "truncated": False, "accepted": False}
    if any(e["drawing"]["status"] != "ok" for e in entries):
        return {**result, "reason": "rejection"}
    objects = [e["drawing"]["geometry"] for e in entries]
    ops = expand(objects[0], whole["rules"][rule])
    if verdict(objects[head], ops, whole["solutions"][rule]) == "ok":
        return {**result, "reason": "already"}
    clauses = constraints(objects, ops)
    domains = [
        (0, 1) if a != b else (0,)
        for a, b in zip(*(o["panels"] for o in objects), strict=True)
    ]

    def candidates():
        for bits in assignments(domains, clauses):
            if all(
                any(
                    vals != (0,) and b == k
                    for b, vals in zip(bits, domains, strict=True)
                )
                for k in range(2)
            ):
                yield bits

    choices = list(islice(candidates(), LIMIT + 1))
    for bits in choices[:LIMIT]:
        obj = combine(objects, bits)
        drawing = {"geometry": obj, "status": "ok"}
        trial = model.draw.solve(drawing, {rule: whole["rules"][rule]})
        sol = trial["solutions"][rule]
        reason = verdict(obj, ops, sol)
        result["attempts"].append({"bits": bits, "verdict": reason, "solution": sol})
        if reason == "ok":
            other = {m: v for m, v in whole["rules"].items() if m != rule}
            entry = model.draw.solve(drawing, other)
            entry["rules"][rule] = whole["rules"][rule]
            entry["solutions"][rule] = sol
            return {**result, "reason": "accepted", "accepted": True, "entry": entry}
    return {
        **result,
        "reason": "exhausted" if choices else "none",
        "truncated": len(choices) > LIMIT,
    }


def sources(root, paired):
    alt = model.archive.old.verify(root / model.STUDY, prior.DRAW)
    choice = model.archive.old.verify(root / prior.STUDY, CHOICE)
    for data, stamp in ((alt, model.stamp(paired)), (choice, prior.protocol(paired))):
        if read(data[0] / "protocol.json") != stamp:
            raise ValueError("Wrong prediction archive")
    return alt, choice, model.archive.archives(root, paired)


def case(src, i):
    alt, choice, original = src
    free, files = model.archive.source(original, i)
    direct, prior_choice = [checked(*v, i) for v in (alt, choice)]
    key = f"case_{i:03d}.json"
    entries = (free, direct["entry"])
    if (
        direct["input"] != files
        or prior_choice["input"] != alt[1][key]
        or chooser.choices(*entries) != prior_choice["choice"]
    ):
        raise ValueError("S29 pairing drift")
    return entries, prior_choice["choice"], [alt[1][key], choice[1][key]]


def rows(root, paired, ids):
    src = sources(root, paired)
    for i in ids:
        entries, heads, files = case(src, i)
        yield {
            "rank": i,
            "input": files,
            "proposals": {k: propose(entries, k, heads[k]) for k in RULES},
        }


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
        if i % 25 == 0:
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
