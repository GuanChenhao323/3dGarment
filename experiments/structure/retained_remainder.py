"""Locate the first obstruction to transfer of a connected training block."""

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from experiments.structure import grade_connected_blocks as prev

old = prev.old
pred = prev.pred
model = prev.model
blocks = prev.blocks
sf = prev.sf
SPEC = Path("docs/retained-remainder.md")
STUDY = "retained_remainder"


def key(part, insert, exact):
    """Canonical colored successor and mate table for a marked partial layout."""
    mate = {}
    for u, v, f in part.links:
        mate[u] = (v, f)
        mate[v] = (u, f)
    tags = {}
    rings = []
    start = 0
    for size in part.sizes:
        rings.append(list(range(start, start + size)))
        start += size
    for ring in part.rings:
        aux = []
        for v, f in ring:
            if insert:
                tags[start] = 3
                aux.append(start)
                mate[v] = (start, f)
                mate[start] = (v, f)
                start += 1
            else:
                tags[v] = 1 + f
        if aux:
            rings.append(aux)
    succ = {}
    for ring in rings:
        if not exact:
            ring = [j for j in ring if j in mate or j in tags] or ring[:1]
        succ.update(zip(ring, ring[1:] + ring[:1], strict=True))

    def walk(root):
        ids = {root: 0}
        queue = [root]
        table = []
        for v in queue:
            u = succ[v]
            if u not in ids:
                ids[u] = len(queue)
                queue.append(u)
            t, f = mate.get(v, (None, -1))
            if t is not None and t not in ids:
                ids[t] = len(queue)
                queue.append(t)
            table.append((tags.get(v, 0), ids[u], ids.get(t, -1), f))
        return tuple(table), queue

    remaining = set(succ)
    out = []
    while remaining:
        v = next(iter(remaining))
        table, component = walk(v)
        remaining.difference_update(component)
        # A root at any marked node is sufficient when that color exists.
        marked = [j for j in component if j in tags]
        roots = marked or component
        out.append(min(table if u == v else walk(u)[0] for u in roots))
    return tuple(sorted(out))


def flatten(graph):
    sizes, links = graph
    index = {
        (p, i): j
        for j, (p, i) in enumerate((p, i) for p, n in sizes.items() for i in range(n))
    }
    return tuple(sizes.values()), tuple(
        sorted((*sorted((index[u], index[v])), int(f)) for u, v, f in links)
    )


def pieces(data):
    sizes, links = blocks.incidence(data)
    adj = [set() for _ in sizes]
    for (p, _), (q, _), _ in links:
        if p != q:
            adj[p].add(q)
            adj[q].add(p)
    return [(b, *blocks.halve(data, a, b)) for a, b in blocks.cuts(adj)]


@lru_cache(maxsize=128)
def library(parts, exact):
    return [
        (b, guest, key(guest, True, exact))
        for b, _, guest in pieces(blocks.layout(parts))
    ]


def witness(host, guest, target, exact):
    if (
        len(host.sizes) + len(guest.sizes) > 40
        or sum(host.sizes) + sum(guest.sizes) + len(host.sizes) + len(guest.sizes) > 320
    ):
        return None
    for data, order in blocks.glue(host, guest):
        try:
            stream = sf.encode(*data)
        except ValueError as exc:
            if str(exc) != "Too many open seams":
                raise
            continue
        tokens = blocks.actions(stream)
        score = old.compare(old.shape(tokens), target)
        if score["exact" if exact else "oriented"]:
            return {"order": order, "actions": tokens}
    return None


def diagnose(host, target, donors, exact):
    a = pieces(host)
    b = pieces(flatten(target))
    if not a:
        return "no_host", None
    if not b:
        return "no_cut", None
    hosts = defaultdict(list)
    for cut, left, _ in a:
        hosts[key(left, False, exact)].append((cut, left))
    queries = defaultdict(list)
    for cut, left, right in b:
        for h, half in hosts.get(key(left, False, exact), []):
            queries[key(right, True, exact)].append((h, half, cut))
    if not queries:
        return "remainder", None
    found = False
    for j, donor in donors:
        for d, right, g in library(donor, exact):
            for h, left, cut in queries.get(g, ()):
                found = True
                proof = witness(left, right, target, exact)
                if proof is not None:
                    return "possible", {
                        "host": h,
                        "target": cut,
                        "donor": j,
                        "block": d,
                        **proof,
                    }
    return ("limit" if found else "donor"), None


SCORES = "77aa20c9bb5c91f5ec50a0de949049be084e4ccb2ed48bf7472090a22c279d18"
BLIND = "22838599043800c66af30fdd710d3eda0e230affd59cd1c5b17b724f2dd3d68a"
METRICS = ("sewn", "exact")


def evaluate(items, sig, ref, bank):
    record, entry, plan = items
    if (
        record["input"][:2] != sig[1:]
        or entry["input"] != sig[2]
        or record["key"] != plan["plans"]["joint"]["actions"]
    ):
        raise ValueError("Mismatched initial plan")
    if not record["unseen"]:
        if record["novel"]:
            raise ValueError("Wrong novelty group")
        return {"unseen": 0, "novel": 0}
    target = old.structure(json.loads(ref["geometry_text"]))
    host = blocks.layout(sf.split(record["key"]))
    baseline = prev.score(blocks.incidence(host), target)
    if baseline != record["baseline"]:
        raise ValueError("Initial score drift")
    donors = [(j, bank[j - 1]) for j in entry["neighbors"][0]]
    s = prev.summary(record, "two", 64)
    out = {}
    for m in METRICS:
        if baseline[prev.METRICS.index(m)]:
            stage, proof = "first", None
        else:
            stage, proof = diagnose(host, target, donors, m == "exact")
        if s[m] and stage not in ("first", "possible"):
            raise ValueError("Lost an S239 witness")
        if stage == "possible":
            stage = "listed" if s[m] else "more"
        out[m] = {"stage": stage, "proof": proof}
    return {"unseen": 1, "novel": record["novel"], **out}


def tables(rows):
    counts = []
    for g, n in (("unseen", 111), ("novel", 42)):
        for m in METRICS:
            seq = [r for r in rows if r[g]]
            if len(seq) != n:
                raise ValueError("Wrong population")
            c = Counter(r[m]["stage"] for r in seq)
            names = (
                "first",
                "no_host",
                "no_cut",
                "remainder",
                "donor",
                "limit",
                "listed",
                "more",
            )
            if sum(c[k] for k in names) != n:
                raise ValueError("Unexpected stage")
            blocked = c["no_host"] + c["no_cut"] + c["remainder"]
            counts.append(
                {
                    "group": g,
                    "metric": m,
                    "n": n,
                    **{k: c[k] for k in names},
                    "blocked": blocked,
                    "possible": n - blocked,
                    "recovered": c["first"] + c["listed"] + c["more"],
                }
            )
    a = counts[2]
    host = int(2 * a["blocked"] >= a["n"] - a["first"])
    search = int(not host and a["more"] >= 3)
    return {
        "remainder_counts.csv": counts,
        "remainder_gate.csv": [
            {"host": host, "search": search, "donor": 1 - host - search}
        ],
    }


def run(root, data, paired, refs, published):
    old.private(root)
    tag = old.read(root / prev.STUDY / "protocol.json")
    if (
        tag["code"] != old.digest(Path(prev.__file__))
        or tag["paired"] != old.digest(paired / "paired.json")
        or tag["refs"] != old.digest(refs)
        or old.digest(data / "protocol.json")
        != old.read(root / pred.STUDY / "protocol.json")["data"]
    ):
        raise ValueError("Input changed")
    archives = {prev.STUDY: SCORES, pred.STUDY: BLIND, "plans": pred.ARCHIVE}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "modules": [
            old.digest(Path(m.__file__)) for m in (prev, pred, blocks, old, model, sf)
        ],
        "helpers": model.signature(
            (
                "score_coupled_images",
                "score_prefix_beam",
                "audit_sewn_order",
                "stitch_topology",
                "score_anonymous_beam",
                "anonymous_pattern",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    bank = sf.corpus(data)
    rows = []
    pilot = 0
    for i, ref in enumerate(old.cohort(paired, refs), 1):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        row = evaluate(items, sig, ref, bank)
        rows.append({"rank": i, "input": sig, **row})
        pilot += row["unseen"]
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 50 == 0:
            print(i, pilot, flush=True)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
