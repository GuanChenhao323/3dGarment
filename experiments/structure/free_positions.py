"""Fill free-edge positions around an invariant ordered sewing plan."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT, plan
from audit_realized_graphs import named
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from read_bundle_roles import emit

from experiments.structure import audit_neighbor_choices as previous
from experiments.structure import evaluate_walk as base
from experiments.structure import execute_neighbors as prior
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

SPEC = Path("docs/free-positions.md")
STUDY = "free_positions"
ARMS = ("degree", "partners", "roles", "shuffled", "visual")


def layout(graph, ops):
    sizes, stitches = graph
    state = {p: [None] * n for p, n in sizes.items()}
    for (a, b, f), op in zip(stitches, ops, strict=True):
        for h, ((p, i), (q, _)) in enumerate(((a, b), (b, a))):
            if state[p][i] is not None:
                raise ValueError("Edge reused")
            role = 0 if op == 0 else {"ease": 1, "gather": 3}[op[0]] + int(h != op[1])
            state[p][i] = (q, f, role)
    for p, row in state.items():
        mask = tuple(int(v is not None) for v in row)
        partners = tuple(v[:2] for v in row if v is not None)
        roles = tuple(v[2] for v in row if v is not None)
        yield p, partners, roles, mask


def ranked(graph):
    sizes, links = graph
    used = {k for a, b, _ in links for k in (a, b)}
    address = {}
    for p, n in sizes.items():
        for j, i in enumerate(i for i in range(n) if (p, i) in used):
            address[p, i] = (p, j)
    return tuple(sorted(sizes)), [(address[a], address[b], f) for a, b, f in links]


def rebind(p, masks):
    graph = named(p)
    names, links = ranked(graph)
    if tuple(sorted(masks)) != names:
        raise ValueError("Panel change")
    at = {k: [i for i, v in enumerate(mask) if v] for k, mask in masks.items()}

    def endpoint(x):
        k, j = x
        return k, at[k][j]

    g = {
        "panels": [{"name": k, "edges": range(len(masks[k]))} for k in names],
        "stitches": [(endpoint(a), endpoint(b), f) for a, b, f in links],
    }
    choice = encode(g)
    if any(choice[k,] != mask for k, mask in masks.items()):
        raise ValueError("Changed number of sewn positions")
    actions = compile_actions(choice)
    _, stitches, _ = plan(actions)
    result = {
        "actions": actions,
        "stitches": stitches,
        "slots": list(names),
        "operations": p["operations"],
    }
    if ranked(named(result)) != (names, links) or len(stitches) != len(p["operations"]):
        raise ValueError("Order changed")
    return result


def fit(data, paired, n):
    meta = read(data / "protocol.json")
    src = paired / "geometry.train.jsonl"
    if (
        meta["paired"] != digest(paired / "paired.json")
        or meta["pilot"]
        or read(paired / "paired.json")["train"]["geometry"]["sha256"] != digest(src)
        or any(
            meta["files"][f] != digest(data / f) for f in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Changed training source")
    labels = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        steps = z["steps"][:, 0]
        offsets = z["offsets"]
    pools = defaultdict(list)
    for j, item in enumerate(islice(records(src), n)):
        a, b = offsets[j : j + 2]
        g = json.loads(target_of(item))
        d = encode(g)
        tokens = steps[a:b].tolist()
        if item["split"] != "train" or tokens != compile_actions(d):
            raise ValueError("Training action drift")
        names, links, order = plan(tokens)
        if len(links) != len(g["stitches"]) or len(names) != len(g["panels"]):
            raise ValueError("Wrong layout")
        ops = [emit((int(labels[a + t, 0]), float(labels[a + t, 1])), 0) for t in order]
        sizes = {x["name"]: len(x["edges"]) for x in g["panels"]}
        lut = dict(zip(names, sizes, strict=True))
        restored = [[[lut[p], i], [lut[q], k], f] for (p, i), (q, k), f in links]
        if restored != g["stitches"]:
            raise ValueError("Operand order drift")
        graph = sizes, [(tuple(v[0]), tuple(v[1]), v[2]) for v in restored]
        for p, u, r, m in layout(graph, ops):
            if m != d[p,]:
                raise ValueError("Bad training mask")
            pools[p, u].append((r, m))
    if j + 1 != n:
        raise ValueError("Lost training examples")
    hist = {k: defaultdict(Counter) for k in ARMS[:-1]}
    rng = np.random.default_rng(1212)
    changed = 0
    for (p, u), rows in sorted(pools.items()):
        for (r, m), j in zip(rows, rng.permutation(len(rows)), strict=True):
            h = rows[j][0]
            changed += int(h != r)
            hist["degree"][p, len(u)][m] += 1
            hist["partners"][p, u][m] += 1
            hist["roles"][p, u, r][m] += 1
            hist["shuffled"][p, u, h][m] += 1
    counts = [sum(max(z.values()) for z in hist[k].values()) for k in ARMS[:-1]]
    total = sum(sum(z.values()) for z in hist["degree"].values())
    if n == 10000 and [total, *counts[:3]] != [109440, 85904, 100440, 100618]:
        raise ValueError("Training statistic drift")
    print("fit", n, total, counts, changed, flush=True)
    return hist, {"n": n, "panels": total, "modal": counts, "changed": changed}


def choose(hist, p, u, r, original, state):
    h = hist["degree"].get((p, len(u)))
    if not h:
        return {m: original for m in ARMS}, 1
    choices = sorted(h, key=lambda k: (k != original, k))

    def mass(c):
        return np.array([c[k] for k in choices], float)

    def smooth(k, key, prior):
        v = mass(hist[k].get(key, Counter())) + 2 * prior
        return v / v.sum()

    degree = mass(h) / sum(h.values())
    partner = smooth("partners", (p, u), degree)
    roles = smooth("roles", (p, u, r), partner)
    shuffled = smooth("shuffled", (p, u, r), partner)
    extra = []
    for m in choices:
        codes = np.zeros(len(state), int)
        codes[: len(m)] = np.array(m) + 1
        extra.append(state[np.arange(len(state)), codes].sum())
    scores = (degree, partner, roles, shuffled, np.log(roles) + extra)
    return {m: choices[int(np.argmax(z))] for m, z in zip(ARMS, scores, strict=True)}, 0


def proposals(p, hist, states):
    source = {}
    candidates = {m: {} for m in ARMS}
    unseen = 0
    for name, u, r, mask in layout(named(p), p["operations"]):
        source[name] = mask
        chosen, miss = choose(hist, name, u, r, mask, states[name])
        unseen += miss
        for m in ARMS:
            candidates[m][name] = chosen[m]
    control = rebind(p, source)
    if any(control[k] != p[k] for k in control):
        raise ValueError("Recompile mismatch")
    results = {}
    for m, masks in candidates.items():
        over = sum(len(v) + 1 for v in masks.values()) > LIMIT
        results[m] = dict(control) if over else rebind(p, masks)
        results[m]["fallback"] = int(over)
    return results, unseen


def protocol(paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": previous.GEN,
        "prior": prior.protocol(paired),
        "helpers": digest(Path(previous.__file__)),
    }


@torch.no_grad()
def run(features, data, serial, plain, root, paired, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / STUDY / "execute"
    out.mkdir(exist_ok=True, parents=True)
    stamp = protocol(paired)
    part = "first" if first else "all"
    if first:
        record_json(out / "protocol.json", stamp)
        _, small = fit(data, paired, 128)
        record_json(out / "pilot_fit.json", small)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed study")
    x, files, _, fits, _ = prior.draw.prev.workspace(
        features, data, serial, plain, root, paired
    )
    a = prior.model.vocabulary(root)
    states, _ = prior.draw.load_model(
        prior.draw.atom.Edges(x.size(1), a),
        root / prior.draw.atom.STUDY / "all/free.pt",
        fits["fits"]["free"]["weights"],
        x,
    )
    hist, info = fit(data, paired, 10000)
    record_json(out / "training.json", info)
    source = root / previous.study.STUDY / "execute"
    archive = prior.check(source, previous.GEN)
    saved = {}
    for i in PILOT if first else range(1, 501):
        e = checked(source, archive, i)
        if e["input"] != files[f"case_{i:03d}.json"]:
            raise ValueError("Image drift")
        state = {p: states[i - 1, lo:hi].numpy().astype(float) for p, lo, hi in a.slots}
        plans, unknown = proposals(e["plans"]["neighbor"], hist, state)
        f = out / f"case_{i:03d}.json"
        obj = json.loads(
            compact(
                {
                    "rank": i,
                    "input": archive[f.name],
                    "plans": plans,
                    "unknown": unknown,
                    "source": digest(out / "protocol.json"),
                }
            )
        )
        if not first and i in PILOT:
            if read(f) != obj:
                raise ValueError("Pilot drift")
        else:
            record_json(f, obj)
        saved[f.name] = digest(f)
    finish(out, part, saved, {})
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
