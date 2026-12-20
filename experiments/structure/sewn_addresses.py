"""Compare raw and sewn-only addresses while keeping the underlying edges unchanged."""

from collections import Counter, defaultdict

from audit_ordered_instructions import annotated, match, quality, rings
from audit_seam_menus import maps
from boundary_bundles import compile_actions
from compare_visible_repairs import pair
from fit_stitch_address_table import predict, swap, vote
from prepare_anonymous import declaration
from probe_mate_length import curve

from experiments.structure.paired_walk import named_keys, shell

READERS = ("named", "ordinal")
DRIFT = ("panel", "edge", "size", "stable")


def structure(obj):
    sizes = {p["name"]: len(p["edges"]) for p in obj["panels"]}
    return sizes, [(tuple(a), tuple(b), f) for a, b, f in obj["stitches"]]


def restore(keys, vocab, case):
    if len(case["picks"]) != len(keys) or any(
        not 0 <= j < len(v) for j, v in zip(case["picks"], vocab, strict=True)
    ):
        raise ValueError("Missing options")
    selected = {
        k: v[j] for k, v, j in zip(keys, vocab, case["picks"], strict=True) if j
    }
    if compile_actions(selected) != case["actions"]:
        raise ValueError("Address replay")
    panels = []
    links = []
    for k, v in selected.items():
        if len(k) == 1:
            panels.append({"name": k[0], "edges": [None] * len(v)})
        else:
            for i, j, code in v:
                a, b = [k[0], i], [k[1], j]
                links.append([b, a, code % 2] if code >= 2 else [a, b, code % 2])
    return {"panels": panels, "stitches": links}


def ordinal(g):
    sizes, links = structure(g)
    used = {x for a, b, _ in links for x in (a, b)}
    index = {}
    panels = []
    for p, n in sizes.items():
        ports = [(p, j) for j in range(n) if (p, j) in used]
        for j, u in enumerate(ports):
            index[u] = (p, j, len(ports))
        panels.append({"name": p, "edges": [None] * max(1, len(ports))})
    if len(index) != 2 * len(links):
        raise ValueError("Repeated or invalid address")
    reduced = {
        "panels": panels,
        "stitches": [
            [list(index[a][:2]), list(index[b][:2]), flag] for a, b, flag in links
        ],
    }
    return reduced, index


def contexts(g):
    return {"named": g, "ordinal": ordinal(g)[0]}


def fit(objects):
    pools = {m: [defaultdict(list) for j in range(3)] for m in READERS}
    n = 0
    for g in objects:
        for m, v in contexts(shell(g)).items():
            for levels, op in zip(named_keys(v), g["relations"], strict=True):
                cls, z, _ = declaration(op)
                for j, k, rev, tie in levels:
                    if not tie:
                        pools[m][j][k].append((swap(cls) if rev else cls, z))
        n += len(g["relations"])
    # Use the existing decoder's second (procedure) slot. No measured vote is fitted.
    return {
        m: [{k: [[0, 0], vote(v)] for k, v in level.items()} for level in bank]
        for m, bank in pools.items()
    }, n


def decisions(g, banks):
    values = {}
    for m, obj in contexts(g).items():
        reports, coverage = predict(obj, banks[m])
        values[m] = {"ops": reports["procedure"], "levels": coverage}
    return {"graph": g, "votes": values}


def labels(obj):
    panels = {p["name"]: p for p in obj["panels"]}
    truth = {}
    for (x, y, _), op in zip(obj["stitches"], obj["relations"], strict=True):
        if op:
            kind, side, value = op
            donor = (x, y)[side]
            name, i = (x, y)[1 - side]
            length = float(curve(panels[name], i).length())
            if not 0 <= length < float("inf"):
                raise ValueError("Bad receiver")
        else:
            kind, donor, value, length = "seam_equal", x, None, 0
        truth[pair(x, y)] = (kind, tuple(donor), value, length)
    return annotated(structure(obj), truth=truth)


def assignments(g, target):
    """All component isomorphisms extend if the two multisets of components coincide."""
    blank = annotated(structure(g), ops=[0] * len(g["stitches"]))
    pred = rings(blank, True)
    dest = rings(target, True)
    if match(pred, dest) < 1:
        raise ValueError("No signed order")
    options = defaultdict(set)
    for a in pred:
        for b in dest:
            for mapping in maps(a, b):
                for u, v in mapping.items():
                    if a[u][1] is not None:
                        options[u].add(v)
    if set(options) != set(blank[1]):
        raise ValueError("Incomplete support")
    return options


def policy(r, m):
    return annotated(structure(r["graph"]), ops=r["votes"][m]["ops"])


def scores(r, target):
    ref = rings(target, True)
    return {m: match(rings(policy(r, m), True), ref) for m in READERS}


def drift(u, w, v, y, a, b):
    if (u[0], w[0]) != (v[0], y[0]):
        return "panel"
    if (u, w) != (v, y):
        return "edge"
    if (a[u[0]], a[w[0]]) != (b[v[0]], b[y[0]]):
        return "size"
    return "stable"


def audit(r, teacher, target):
    g = r["graph"]
    opts = assignments(g, target)
    x = ordinal(g)[1]
    y = ordinal(teacher["graph"])[1]
    before = {m: policy(teacher, m)[1] for m in READERS}
    after = {m: policy(r, m)[1] for m in READERS}
    sizes, links = structure(g)
    ref, truth = target
    details = []
    for u, w, f in links:
        if len(opts[u]) != 1:
            details.append({"drift": "ambiguous"})
            continue
        (v,) = opts[u]
        mate, flag, op = truth[v]
        if opts[w] != {mate} or flag != f:
            raise ValueError("Bad endpoint")
        tag = drift(u, w, v, mate, sizes, ref)
        keep = (x[u], x[w]) == (y[v], y[mate])
        row = {"drift": tag, "kept": int(keep)}
        for m in READERS:
            a, b = before[m][v][2], after[m][u][2]
            if (m == "ordinal" and keep or m == "named" and tag == "stable") and a != b:
                raise ValueError("Identical address changed")
            row[m] = [quality(a, op), quality(b, op)]
        details.append(row)
    return details


def summarize_details(details, method):
    out = Counter()
    for v in details:
        if v["drift"] == "ambiguous":
            out["ambiguous"] += 1
            continue
        a, b = v[method]
        out["unique"] += 1
        out["ordinal_same"] += v["kept"]
        out["repaired"] += int(a < 3 <= b)
        out["broken"] += int(b < 3 <= a)
        out["retained_error"] += int(a < 3 and b < 3)
        out["retained_correct"] += int(a >= 3 and b >= 3)
        out["full_gain"] += int(a < 4 <= b)
        out["full_loss"] += int(b < 4 <= a)
    return out
