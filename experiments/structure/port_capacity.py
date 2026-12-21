import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from sewable.gen.stitch_program import compact

"""Find a witness in the learned local alphabet for a target with arbitrary panel names."""
from collections import defaultdict

from audit_ordered_instructions import annotated, match, quality, rings

from experiments.structure import grade_port_layouts as grade
from experiments.structure import port_panels as model

LIMIT = 100000


def index(raw, typed):
    variants = sorted(raw if typed else {(p, model.untyped(v)) for p, v in raw})
    by_mask = defaultdict(list)
    for p, v in variants:
        mask = tuple(f if q else -1 for _, q, _, f, _ in v)
        for r in range(len(v)):
            by_mask[mask[r:] + mask[:r]].append((p, v, r))
    return by_mask


def domain(target, bank, lookup, typed, level):
    sizes, links = target
    result = {}
    for name, n in sizes.items():
        mask = tuple(links[name, j][1] if (name, j) in links else -1 for j in range(n))
        options = {}
        for p, v, r in lookup[mask]:
            slots = {name: p}
            ports = {}
            good = True
            for key, j, rev in model.contacts(p, v):
                i = (j - r) % n
                peer, _, truth = links[name, i]
                q = v[j][1]
                if slots.setdefault(peer[0], q) != q:
                    good = False
                    break
                default, nums = bank[key[:4]]
                c = key[4] if typed else default
                if level > 1:
                    local = (
                        "seam_equal" if c == 0 else "ease" if c < 3 else "gather",
                        bool(c and (c - 1) % 2 == rev),
                        nums[c],
                        None,
                    )
                    if quality(local, truth) < level:
                        good = False
                        break
                edge = tuple(sorted(((name, i), peer)))
                # Both endpoints use the orientation of the earlier target address.
                label = (key, rev ^ int((name, i) > peer))
                if ports.setdefault(edge, label) != label:
                    good = False
                    break
            if good and len(set(slots.values())) == len(slots):
                dedup = (tuple(sorted(slots.items())), tuple(sorted(ports.items())))
                options.setdefault(dedup, (p, v, r, slots, ports))
        result[name] = list(options.values())
    return result


def search(candidates, limit=LIMIT):
    nodes = 0

    def visit(left, slots, inverse, ports, chosen):
        nonlocal nodes
        nodes += 1
        if nodes > limit:
            raise OverflowError("Node limit")
        if not left:
            return chosen
        key = min(left, key=lambda k: (len(left[k]), k))
        for candidate in left[key]:
            _, _, _, s, t = candidate
            assigned = slots | s
            inv = inverse | {p: k for k, p in s.items()}
            used = ports | t
            remaining = {}
            for k, choices in left.items():
                if k == key:
                    continue
                allowed = [
                    z
                    for z in choices
                    if all(
                        assigned.get(u, p) == p and inv.get(p, u) == u
                        for u, p in z[3].items()
                    )
                    and all(used.get(e, v) == v for e, v in z[4].items())
                ]
                if not allowed:
                    break
                remaining[k] = allowed
            else:
                witness = visit(
                    remaining, assigned, inv, used, {**chosen, key: candidate}
                )
                if witness is not None:
                    return witness
        return None

    try:
        found = visit(candidates, {}, {}, {}, {})
        return int(found is not None), found, nodes
    except OverflowError:
        return -1, None, nodes


def certify(target, bank, lookup, typed, level):
    choices = domain(target, bank, lookup, typed, level)
    local = int(all(choices.values()))
    state, witness, nodes = search(choices)
    plan = None
    if state == 1:
        plan = model.assemble(
            [(p, v) for p, v, _, _, _ in witness.values()], bank, typed
        )
        proposed = annotated(grade.layout(plan), ops=plan["operations"])
        if match(rings(proposed, False), rings(target, False)) < level:
            raise ValueError("Invalid witness")
    return {"supported": state, "local": local, "nodes": nodes, "plan": plan}


base = model.base
g = grade.g
old = g.old
SPEC = Path("docs/port-capacity.md")
STUDY = model.STUDY + "/capacity"
LEVELS = {"shape": 1, "roles": 3, "full": 4}


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": grade.protocol(features, paired, refs),
        "limit": LIMIT,
    }


def rows(features, root, paired, refs, ids):
    src = grade.drawing.sources(features, root, paired)
    prior = g.sp.verify(root / g.STUDY, grade.baseline.FULL)
    if read(prior[0] / "protocol.json") != g.protocol(features, paired, refs):
        raise ValueError("Different reference")
    raw, bank = model.train(paired, 10000)
    indices = {m: index(raw, m == "typed") for m in model.ARMS}
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        meta = checked(*prior, i)
        plans = checked(*src, i)["plans"]
        ref = truth[i - 1]
        target = annotated(
            old.structure(json.loads(ref["geometry_text"])),
            truth=old.expected(*old.reference(ref)),
        )
        gold = rings(target, False)
        scores = {}
        for m in model.ARMS:
            plan = plans[m]
            predicted = (
                0
                if "failure" in plan
                else match(
                    rings(annotated(grade.layout(plan), ops=plan["operations"]), False),
                    gold,
                )
            )
            upper = 1
            for name, level in LEVELS.items():
                v = (
                    certify(target, bank, indices[m], m == "typed", level)
                    if upper
                    else {
                        "supported": 0,
                        "local": int(
                            all(
                                domain(
                                    target, bank, indices[m], m == "typed", level
                                ).values()
                            )
                        ),
                        "nodes": 0,
                        "plan": None,
                    }
                )
                v["hit"] = int(predicted >= level)
                if v["hit"] and v["supported"] == 0:
                    raise ValueError("False negative")
                upper = int(v["supported"] != 0)
                scores[m + "_" + name] = v
        yield {
            "rank": i,
            "input": [v[1][f] for v in (src, prior)],
            "scores": scores,
            "novel": meta["novel"],
            "unseen": meta["unseen"],
        }


def tables(result):
    summary = []
    for scope, n in g.TAGS.items():
        rows = [r for r in result if scope == "all" or r[scope]]
        if len(rows) != n:
            raise ValueError("Denominator drift")
        for m in model.ARMS:
            for name in LEVELS:
                v = [r["scores"][m + "_" + name] for r in rows]
                summary.append(
                    {
                        "scope": scope,
                        "method": m,
                        "condition": name,
                        "n": n,
                        "local": sum(x["local"] for x in v),
                        "supported": sum(x["supported"] == 1 for x in v),
                        "unknown": sum(x["supported"] < 0 for x in v),
                        "hits": sum(x["hit"] for x in v),
                        "max_nodes": max(x["nodes"] for x in v),
                    }
                )
    return {"port_capacity.csv": summary}


def run(features, root, paired, refs, first, published):
    private(root)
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
