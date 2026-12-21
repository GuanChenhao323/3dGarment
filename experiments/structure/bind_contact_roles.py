"""Bind S48 roles to real image-generated edge addresses and project before grading."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch
from audit_ordered_instructions import annotated
from audit_realized_graphs import named
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import draw_turning as free
from experiments.structure import grade_contact_drawings as drawing
from experiments.structure import grade_contact_roles as parent
from sewable.gen.stitch_program import compact, expand

m = parent.model
s = m.support
im = m.image
base = s.base
STUDY = m.STUDY + "/bind"
LAYOUT = {"fixed": "coupled", "count": "local"}


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(Path("docs/bind-contact-roles.md")),
        "source": m.protocol(features, paired),
        "roles": parent.DRAW,
        "original": drawing.study.stamp(paired),
        "draw": drawing.DRAW,
        "solver": digest(Path(drawing.study.draw.__file__)),
        "free": free.protocol(paired),
    }


def inventory(pair, roles):
    return tuple(
        sorted(c - 1 if pair[0] == pair[1] and c in (2, 4) else c for c in roles)
    )


def train(paired, n):
    bank = defaultdict(lambda: defaultdict(list))
    for _, _, obj in base.rows(paired, "program", 0, n):
        for (p, q, num), idx in im.groups(obj["stitches"]).items():
            seq = tuple(im.role(obj["relations"][i], rev) for i, rev in idx)
            values = tuple(
                obj["relations"][i][2] if c else 0.0
                for c, (i, _) in zip(seq, idx, strict=True)
            )
            bank[p, q, inventory((p, q), seq)][seq].append(values)
    table = {}
    for key, records in bank.items():
        seq = min(records, key=lambda v: (-len(records[v]), v))
        amounts = tuple(float(median(t)) for t in zip(*records[seq], strict=True))
        table[key] = (seq, amounts)
    print("bind training", n, len(table), flush=True)
    return table


def bind(plan, labels, table):
    names, groups = m.unpack(labels)
    layout = named(plan)
    if tuple(sorted(layout[0])) != names:
        raise ValueError("Roster changed")
    ops = list(plan["operations"])
    for (p, q, count), idx in im.groups(layout[1]).items():
        desired = groups[p, q]
        if len(desired) != count:
            raise ValueError("Wrong count")
        previous = tuple(im.role(ops[j], rev) for j, rev in idx)
        if inventory((p, q), previous) == desired:
            continue
        order, amounts = table[p, q, desired]
        for (j, rev), a, b, v in zip(idx, previous, order, amounts, strict=True):
            if a != b:
                ops[j] = im.emit(b, v, rev)
    if s.bundles(annotated(layout, ops=ops)) != (names, groups):
        raise ValueError("Address binding drift")
    return ops


def sources(features, root, paired):
    roles = s.g.sp.verify(root / m.STUDY, parent.DRAW)
    saved = s.g.sp.verify(root / drawing.study.STUDY / "draw", drawing.DRAW)
    for v, stamp in (
        (roles, m.protocol(features, paired)),
        (saved, drawing.study.stamp(paired)),
    ):
        if read(v[0] / "protocol.json") != stamp:
            raise ValueError("Incompatible generation")
    return (
        roles,
        saved,
        drawing.study.sources(root, paired),
        free.archives(root, paired),
    )


def case(src, i):
    roles, saved, plans, files = src
    r, d = [checked(*v, i) for v in (roles, saved)]
    owners, codes, items, _ = drawing.study.load(plans, i)
    key = f"case_{i:03d}.json"
    if (
        r["input"][0] != plans[1][1][key]
        or d["input"] != r["input"][0]
        or d["owners"] != owners
    ):
        raise ValueError("Inconsistent source")
    original, proof = free.source(files, i)
    entries = {"coupled": original, **d["outputs"]}
    pairs = {}
    for name, k in LAYOUT.items():
        if owners[k] == "rejected":
            pairs[name] = (items[k], None)
            continue
        entry = entries[owners[k]]
        if (
            entry["rules"] != codes[k]
            or items[k]["operations"] != codes[k]["program"]
            or entry["drawing"]["status"] != "ok"
        ):
            raise ValueError("Unexpected drawing")
        pairs[name] = (items[k], entry)
    return pairs, r["outputs"], [roles[1][key], saved[1][key], *proof]


def rows(features, root, paired, ids, table):
    src = sources(features, root, paired)
    for i in ids:
        items, pred, files = case(src, i)
        outputs = {}
        for name, (plan, entry) in items.items():
            if entry is None:
                outputs[name] = {"rejection": plan["failure"]}
                continue
            ops = bind(plan, pred[name], table)
            expand(entry["drawing"]["geometry"], ops)
            changes = sum(x != y for x, y in zip(ops, plan["operations"], strict=True))
            answer = {"codes": ops, "changes": changes}
            if changes:
                answer["solution"] = drawing.study.draw.solve(
                    entry["drawing"], {"program": ops}
                )["solutions"]["program"]
            outputs[name] = answer
        yield {"rank": i, "input": files, "outputs": outputs}


def run(features, root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first:
        train(paired, 128)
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
    for i, r in zip(
        ids, rows(features, root, paired, ids, train(paired, 10000)), strict=True
    ):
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
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
