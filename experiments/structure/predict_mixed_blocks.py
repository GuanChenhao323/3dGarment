"""Mix serial and connected edits under a shared search and output budget."""

import argparse
import json
from collections import Counter, deque
from functools import lru_cache
from itertools import islice
from pathlib import Path

from anonymous_pattern import FREE
from audit_sewn_order import sewn

from experiments.structure import grade_connected_blocks as base

old = base.old
vote = base.vote
model = base.model
b = base.blocks
sf = base.sf
STUDY = "predict_mixed_blocks"
SPEC = Path("docs/mixed-replacement.md")
BANKS = ("serial", "two", "mix", "total", "profile")
BUDGETS = (4, 64)
ARCHIVES = {
    base.pred.STUDY: "22838599043800c66af30fdd710d3eda0e230affd59cd1c5b17b724f2dd3d68a",
    **{k: vote.SOURCES[k] for k in ("plans", "typed_draw", "typed_repeat_draw")},
    vote.PRED: base.PICKS,
}


@lru_cache(maxsize=4096)
def profile(parts):
    return tuple(len(r) - 1 - r[1:].count(FREE) for r in parts)


def families(host, donor, mode):
    h, g = profile(host), profile(donor)
    if mode == "serial":
        for i in range(2, len(h) - 1):
            for j in range(2, len(g) - 1):
                if host[i][0] != donor[j][0]:
                    continue
                for k, t in enumerate((host[:i] + donor[j:], donor[:j] + host[i:])):
                    d = h[:i] + g[j:] if k == 0 else g[:j] + h[i:]
                    if len(t) > 40 or sum(map(len, t)) > 320:
                        yield None
                    elif sum(d):
                        yield tuple(sorted(d)), [i, j, k], t
        return
    lib = b.split_graph(donor)
    for sig, entries in sorted(
        b.split_graph(host).items(), key=lambda q: (len(q[0]), q[0])
    ):
        for removed, a, _ in entries:
            if sig not in lib:
                continue
            keep = tuple(x for i, x in enumerate(h) if i not in removed)
            for added, _, v in lib[sig]:
                d = tuple(sorted((*keep, *(g[i] for i in added))))
                invalid = len(d) > 40 or sum(a.sizes) + sum(v.sizes) + len(d) > 320
                for data, order in b.glue(a, v):
                    yield None if invalid else (d, [removed, added, *order], data)


def rotate(iterators):
    q = deque(iterators)
    while q:
        it = q.popleft()
        try:
            value = next(it)
        except StopIteration:
            continue
        yield value
        q.append(it)


def stream(host, donors, mode):
    def source(j, rank, parts):
        for x in families(host, parts, mode):
            yield None if x is None else (mode, j, rank, *x)

    return rotate([source(i, r, t) for t, (i, r) in donors.items()])


def pool(host, donors):
    unique = {}
    for rank, (i, t) in enumerate(donors, 1):
        unique.setdefault(t, (i, rank))
    return list(islice(rotate([stream(host, unique, k) for k in BANKS[:2]]), 4096))


def emit(z):
    mode, j, r, d, edit, payload = z
    if mode == "serial":
        t = payload
        data = b.layout(t)
    else:
        data = payload
        try:
            t = sf.encode(*data)
        except ValueError as exc:
            if str(exc) != "Too many open seams":
                raise
            return None
    if tuple(sorted(profile(t))) != d:
        raise ValueError("Degree shortcut invalid")
    return b.identity(data), {
        "mode": mode,
        "donor": j,
        "position": r,
        "edit": edit,
        "actions": b.actions(t),
    }


def allocate(candidates, host_key, mode, cache, budget=64):
    queues = {}
    for i, z in enumerate(candidates):
        if z is None:
            continue
        d = z[3]
        key = {"mix": 0, "total": sum(d), "profile": d}[mode]
        queues.setdefault(key, deque()).append(i)
    seen = {host_key}
    chosen = []
    active = deque(queues.values())
    while active and len(chosen) < budget:
        q = active.popleft()
        while q:
            i = q.popleft()
            if i not in cache:
                cache[i] = emit(candidates[i])
            if cache[i] is None:
                continue
            key, candidate = cache[i]
            if key in seen:
                continue
            seen.add(key)
            chosen.append(candidate)
            if q:
                active.append(q)
            break
    return chosen


@lru_cache(maxsize=8192)
def structure(t):
    parts = sf.split(t)
    data = b.layout(parts)
    return (
        tuple(sorted(profile(parts))),
        sewn(b.incidence(data), True),
        b.identity(data),
    )


def evidence(actions, voters):
    prof, order, contour = structure(tuple(actions))
    return [
        sum(a == sum(prof) // 2 for a in voters[0]),
        voters[1][prof],
        voters[2][order],
        voters[3][contour],
    ]


def choices(scores):
    result = {}
    for n in BUDGETS:
        s = scores[: n + 1]
        result[str(n)] = {
            "count": max(range(len(s)), key=lambda i: s[i][0]),
            "degree": max(range(len(s)), key=lambda i: s[i][1:]),
        }
    return result


def prepare(items, sig):
    initial, plans, one, reps, picks = items
    if (
        initial["input"] != sig[1]
        or one["input"] != sig[1]
        or reps["input"] != sig[2]
        or picks["input"][3:] != sig[1:4]
    ):
        raise ValueError("Different prediction source")
    host = plans["plans"]["joint"]["actions"]
    if host != one["plans"]["joint"]["actions"]:
        raise ValueError("Changed host")
    runs = {vote.ORDER[0][0]: one["plans"], **reps["plans"]}
    nine = [structure(tuple(runs[s][k]["actions"])) for s, k in vote.ORDER]
    counts = [sum(d) // 2 for d, _, _ in nine]
    if len(nine) != 9 or counts != picks["voters"]:
        raise ValueError("Changed votes")
    return host, (counts, *(Counter(v) for v in zip(*nine, strict=True)))


def generate(items, sig, bank):
    host, voters = prepare(items, sig)
    parts = sf.split(host)
    first = items[0]
    donors = [(j, bank[j - 1]) for j in first["neighbors"][0]]
    candidates = pool(parts, donors)
    key = b.identity(b.layout(parts))
    cache = {}
    outputs = {}
    for k in BANKS:
        control = k in BANKS[:2]
        seq = (
            first["outputs"][k]["items"]
            if control
            else allocate(candidates, key, k, cache)
        )
        scores = [evidence(host, voters)] + [
            evidence(u["actions"], voters) for u in seq
        ]
        outputs[k] = {"scores": scores, "choices": choices(scores)}
        if not control:
            outputs[k]["items"] = seq
    return {"outputs": outputs, "trials": len(candidates), "examined": len(cache)}


def run(root, data, full, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "data": old.digest(data / "protocol.json"),
        "modules": [
            old.digest(Path(m.__file__)) for m in (base, b, sf, old, vote, model)
        ],
        "helpers": model.signature(
            (
                "layout_control",
                "stitch_topology",
                "audit_sewn_order",
                "anonymous_pattern",
                "select_graph_ridge",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    source = old.digest(out / "protocol.json")
    if full and not published:
        old.base.check(out, "first")
    bank = sf.corpus(data)
    if len(bank) != 10000:
        raise ValueError("Bank drift")
    rows = []
    for i in range(1, 501 if full else 9):
        name = f"case_{i:03d}.json"
        sig = [idx[name] for _, idx in arc]
        path = out / name
        if i > 8 and not published and path.exists():
            record = old.read(path)
            if (
                record.pop("source") != source
                or record["input"] != sig
                or record["rank"] != i
            ):
                raise ValueError("Bad restart")
        else:
            items = [old.checked(p, idx, i) for p, idx in arc]
            record = {"rank": i, "input": sig, **generate(items, sig, bank)}
            if not published and not path.exists():
                tmp = path.with_suffix(".pending")
                try:
                    old.record_json(
                        tmp, json.loads(json.dumps({"source": source, **record}))
                    )
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        rows.append(record)
        if i <= 8 or i % 25 == 0:
            print(i, record["trials"], record["examined"], flush=True)
        if i == 8:
            model.save(out, "first", rows, published)
    if full:
        model.save(out, "all", rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
