"""Exhaustive anonymous donor joins using only necessary count and degree filters."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from anonymous_pattern import CLOSE, OPEN
from audit_sewn_order import sewn
from stitch_topology import contour_key

from experiments.structure import retained_remainder as saved

prev = saved.prev
pred = prev.pred
blocks = prev.blocks
sf = prev.sf
old = prev.old
model = prev.model
STUDY = "exhaustive_joins_checked"
SPEC = Path("docs/exhaustive-joins.md")


def degrees(graph):
    sizes, links = graph
    used = Counter(p for a, b, _ in links for p, _ in (a, b))
    return tuple(sorted(used[p] for p in sizes))


def degree_half(half):
    used = {v for a, b, _ in half.links for v in (a, b)}
    used.update(v for ring in half.rings for v, _ in ring)
    start = 0
    counts = []
    for n in half.sizes:
        counts.append(sum(i in used for i in range(start, start + n)))
        start += n
    return counts


@lru_cache(maxsize=256)
def get_blocks(parts, keep):
    out = []
    for sig, choices in blocks.split_graph(parts).items():
        for cut, a, b in choices:
            half = a if keep else b
            out.append((sig, cut, half, degree_half(half)))
    return out


def candidate_parts(host, donor, deg):
    # Match the retained and inserted degree lists before considering attachment order.
    inputs = {}
    for sig, g, b, count in get_blocks(donor, False):
        inputs.setdefault((sig, len(count)), []).append((g, b, count))
    for sig, h, a, count in get_blocks(host, True):
        for g, b, more in inputs.get((sig, len(deg) - len(count)), ()):
            if tuple(sorted(count + more)) != deg:
                continue
            if sum(a.sizes) + sum(b.sizes) + len(deg) > 320 or len(deg) > 40:
                continue
            for data, order in blocks.glue(a, b):
                try:
                    t = sf.encode(*data)
                except ValueError as exc:
                    if str(exc) != "Too many open seams":
                        raise
                    continue
                yield t, [h, g, *order]


@lru_cache(maxsize=384)
def counts(t):
    result = [0]
    for row in t:
        result.append(result[-1] + sum(OPEN <= v < CLOSE for v in row[1:]))
    return result


def serial(host, donor, n, total):
    x, y = counts(host), counts(donor)
    if n > 40:
        return
    for i in range(2, len(host) - 1):
        for k, j in enumerate((i + len(donor) - n, n + i - len(host))):
            if not 2 <= j <= len(donor) - 2 or host[i][0] != donor[j][0]:
                continue
            m = x[i] + y[-1] - y[j] if k == 0 else y[j] + x[-1] - x[i]
            if m != total:
                continue
            t = host[:i] + donor[j:] if k == 0 else donor[:j] + host[i:]
            if sum(map(len, t)) <= 320:
                yield t, [i, j, k]


def enumerate_hits(host, donors, target, mode):
    exact = contour_key(*target)
    order = sewn(target, True)
    deg = degrees(target)
    hits = {}
    seen = set()

    def check(t, source, edit):
        if t in seen:
            return
        seen.add(t)
        x = blocks.incidence(blocks.layout(t))
        if degrees(x) != deg or sewn(x, True) != order:
            return
        is_exact = contour_key(*x) == exact
        proof = {"actions": blocks.actions(t), "donor": source, "edit": edit}
        hits.setdefault("sewn", proof)
        if is_exact:
            hits["exact"] = proof

    check(host, 0, [])
    for i, donor in donors:
        if "exact" in hits:
            break
        stream = (
            serial(host, donor, len(deg), len(target[1]))
            if mode == "serial"
            else candidate_parts(host, donor, deg)
        )
        for t, edit in stream:
            check(t, i, edit)
            if "exact" in hits:
                break
    for k, proof in hits.items():
        v = old.compare(old.shape(proof["actions"]), target)
        if not v["oriented" if k == "sewn" else "exact"]:
            raise ValueError("Unverified match")
        if proof["donor"]:
            data = prev.rebuild(host, dict(donors)[proof["donor"]], proof["edit"], mode)
            if data != blocks.layout(sf.split(proof["actions"])):
                raise ValueError("Wrong splice")
    return hits


def evaluate(items, sig, bank, ref):
    record, entry, plan = items
    if (
        record["input"][:2] != sig[1:]
        or entry["input"] != sig[2]
        or record["key"] != plan["plans"]["joint"]["actions"]
    ):
        raise ValueError("Changed plans")
    if not record["unseen"]:
        return {"unseen": 0, "novel": 0}
    target = old.structure(json.loads(ref["geometry_text"]))
    host = sf.split(record["key"])
    lookup = {}
    for j in entry["neighbors"][0]:
        lookup.setdefault(bank[j - 1], j)
    donors = [(j, d) for d, j in lookup.items()]
    result = {"unseen": 1, "novel": record["novel"]}
    for mode in ("serial", "two"):
        hits = enumerate_hits(host, donors, target, mode)
        prior = prev.summary(record, mode, 64)
        if any(prior[k] and k not in hits for k in saved.METRICS):
            raise ValueError("Missing finite hit")
        result[mode] = hits
        result[mode + "_64"] = {k: prior[k] for k in saved.METRICS}
    return result


def tables(rows):
    out = []
    for g, n in (("unseen", 111), ("novel", 42)):
        seq = [r for r in rows if r[g]]
        if len(seq) != n:
            raise ValueError("Wrong group")
        for m in saved.METRICS:
            c = Counter()
            for r in seq:
                a = m in r["serial"]
                b = m in r["two"]
                if b != (r["stage"][m] in ("first", "listed", "more")):
                    raise ValueError("Independent searches disagree")
                c[
                    "both" if a and b else "serial" if a else "two" if b else "neither"
                ] += 1
                c["blocked_serial"] += int(
                    a and r["stage"][m] in ("no_host", "no_cut", "remainder")
                )
                for k in ("serial", "two"):
                    c[k + "_64"] += r[k + "_64"][m]
            fields = (
                "serial_64",
                "two_64",
                "both",
                "serial",
                "two",
                "neither",
                "blocked_serial",
            )
            out.append({"group": g, "metric": m, "n": n, **{k: c[k] for k in fields}})
    return {
        "exhaustive_hits.csv": out,
        "exhaustive_gate.csv": [{"interface": int(out[2]["blocked_serial"] >= 3)}],
    }


def run(root, data, paired, refs, archive, published):
    old.private(root)
    source = old.read(root / prev.STUDY / "protocol.json")
    if (
        source["refs"] != old.digest(refs)
        or source["paired"] != old.digest(paired / "paired.json")
        or old.digest(data / "protocol.json")
        != old.read(root / pred.STUDY / "protocol.json")["data"]
    ):
        raise ValueError("Cohort drift")
    parents = {
        prev.STUDY: saved.SCORES,
        pred.STUDY: saved.BLIND,
        "plans": pred.ARCHIVE,
        saved.STUDY: archive,
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in parents.items()]
    tag = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": parents,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (saved, prev, pred, blocks, old, model, sf)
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
        old.record_json(out / "protocol.json", tag)
    if old.read(out / "protocol.json") != tag:
        raise ValueError("Protocol changed")
    bank = sf.corpus(data)
    rows = []
    for i, ref in enumerate(old.cohort(paired, refs), 1):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc[:3]]
        row = evaluate(items, sig[:3], bank, ref)
        other = old.checked(*arc[3], i)
        if (
            other["input"] != sig[:3]
            or row["unseen"] != other["unseen"]
            or row["novel"] != other["novel"]
        ):
            raise ValueError("Wrong cross-check")
        if row["unseen"]:
            row["stage"] = {k: other[k]["stage"] for k in saved.METRICS}
        rows.append({"rank": i, "input": sig, **row})
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 50 == 0:
            print(i, flush=True)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
